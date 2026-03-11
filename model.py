import torch
import torch.nn as nn
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


# ── isolated submodules ────────────────────────────────────────────────────────

class EncoderOnly(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.encoder = base_model.model.encoder

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_features).last_hidden_state


class ThinkerOnly(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.thinker = base_model.model.thinker

    def forward(self, encoder_hidden: torch.Tensor) -> torch.Tensor:
        return self.thinker(encoder_hidden).last_hidden_state


class DecoderOnly(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.decoder = base_model.model.decoder
        self.lm_head = base_model.lm_head

    def forward(self, input_ids, encoder_hidden_states, past_key_values=None):
        out = self.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = self.lm_head(out.last_hidden_state)
        return logits, out.past_key_values


# ── graph-captured inference ───────────────────────────────────────────────────

class QwenASRGraphed:
    """
    Encoder and thinker captured as CUDA graphs.
    Decoder runs in eager (dynamic KV cache — graph capture pending static cache impl).

    Shapes:
        mel input  : (1, 128, 3000)   — 30s window, 128 mel bins, 100fps
        enc output : (1, 1500, 512)   — after conv downsampling
        thinker out: (1, 1500, 512)   — same shape, bidirectional attn
    """

    WARMUP_STEPS = 3

    def __init__(self, model_id: str = "Qwen/Qwen3-ASR-0.6B", dtype=torch.float16):
        self.dtype = dtype
        self.device = torch.device("cuda")

        print(f"loading {model_id} ...")
        base = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="cuda",
        )
        base.eval()

        self.encoder  = EncoderOnly(base).to(self.device)
        self.thinker  = ThinkerOnly(base).to(self.device)
        self.decoder  = DecoderOnly(base).to(self.device)

        self.config        = base.config
        self.eos_token_id  = base.config.eos_token_id
        self.bos_token_id  = base.config.decoder_start_token_id

        # static io buffers for graph replay
        self._static_mel       = torch.zeros(1, 128, 3000,   device=self.device, dtype=dtype)
        self._static_enc_out   = torch.zeros(1, 1500, 512,   device=self.device, dtype=dtype)
        self._static_thinker_out = torch.zeros(1, 1500, 512, device=self.device, dtype=dtype)

        self._g_enc     = None
        self._g_thinker = None

        self._capture_encoder()
        self._capture_thinker()

    # ── graph capture ──────────────────────────────────────────────────────────

    def _capture_encoder(self):
        print("capturing encoder graph ...")
        with torch.no_grad():
            for _ in range(self.WARMUP_STEPS):
                _ = self.encoder(self._static_mel)
            torch.cuda.synchronize()

            self._g_enc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_enc):
                self._static_enc_out = self.encoder(self._static_mel)
        print("  encoder captured")

    def _capture_thinker(self):
        print("capturing thinker graph ...")
        with torch.no_grad():
            for _ in range(self.WARMUP_STEPS):
                _ = self.thinker(self._static_enc_out)
            torch.cuda.synchronize()

            self._g_thinker = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_thinker):
                self._static_thinker_out = self.thinker(self._static_enc_out)
        print("  thinker captured")

    # ── inference ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (1, 128, 3000) fp16 on cuda → thinker output (1, 1500, 512)"""
        self._static_mel.copy_(mel)
        self._g_enc.replay()
        enc = self._static_enc_out.clone()

        # thinker — also graphed, input is enc output
        self._static_enc_out.copy_(enc)
        self._g_thinker.replay()
        return self._static_thinker_out.clone()

    @torch.no_grad()
    def decode(self, encoder_out: torch.Tensor, max_new_tokens: int = 256) -> list[int]:
        """Eager autoregressive decode. Returns token id list."""
        input_ids  = torch.tensor([[self.bos_token_id]], device=self.device)
        pkv        = None
        generated  = []

        for _ in range(max_new_tokens):
            logits, pkv = self.decoder(
                input_ids=input_ids,
                encoder_hidden_states=encoder_out,
                past_key_values=pkv,
            )
            next_token = logits[:, -1, :].argmax(-1)
            token_id   = next_token.item()

            if token_id == self.eos_token_id:
                break

            generated.append(token_id)
            input_ids = next_token.unsqueeze(0)

        return generated
