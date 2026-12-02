import torch
from torch import device, nn
from transformers import HubertModel
from voice_changer.RVC.embedder.Embedder import Embedder


class HubertModelWithFinalProj(HubertModel):
    """
    Subclasses transformers.HubertModel and adds the final_proj linear layer
    that RVC v1 needs for 256-dim output.  Matches Applio's implementation
    exactly (rvc/lib/utils.py).
    """

    def __init__(self, config):
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)


class FairseqHubert(Embedder):
    def loadModel(self, file: str, dev: device, isHalf: bool = True) -> Embedder:
        """
        Load a HuggingFace-format HuBERT model from a directory.

        Args:
            file: Path to the model directory containing config.json and
                  pytorch_model.bin (e.g. 'pretrain/contentvec').
            dev:  Torch device to place the model on.
            isHalf: Whether to use half-precision (fp16).
        """
        super().setProps("hubert_base", file, dev, isHalf)

        try:
            model = HubertModelWithFinalProj.from_pretrained(file)
        except Exception as e:
            raise RuntimeError(
                f"[Voice Changer][HuBERT] Failed to load model from '{file}': {e}"
            ) from e

        model.eval()
        model.requires_grad_(False)
        model = model.to(dev)
        if isHalf:
            model = model.half()

        self.model = model
        self._full_layers = getattr(getattr(model, "encoder", None), "layers", None)
        # False -> always use the last layer (Applio behaviour, --hubert_v1_last_layer true)
        self.honorOutputLayer = True
        self._truncated: dict[int, nn.ModuleList] = {}
        return self

    def _run(self, feats: torch.Tensor, n_layers: int | None):
        """Forward pass that stops after `n_layers` transformer layers.

        RVC v1 models were trained on HuBERT layer 9 (RVC WebUI and upstream
        w-okada used output_layer=9). Running only those 9 of 12 layers is both
        the original behaviour for v1 and ~25% less embedder work. The layers
        are shared, not copied, so this costs no extra memory.
        """
        layers = self._full_layers
        if n_layers is None or layers is None or not (0 < n_layers < len(layers)):
            return self.model(feats)["last_hidden_state"]

        sub = self._truncated.get(n_layers)
        if sub is None:
            sub = nn.ModuleList(list(layers)[:n_layers])
            self._truncated[n_layers] = sub
        encoder = self.model.encoder
        encoder.layers = sub
        try:
            return self.model(feats)["last_hidden_state"]
        finally:
            encoder.layers = layers

    def extractFeatures(
        self, feats: torch.Tensor, embOutputLayer=9, useFinalProj=True
    ) -> torch.Tensor:
        """
        Extract HuBERT features from audio.

        Args:
            feats:          Input tensor of shape (1, T).
            embOutputLayer: HuBERT layer whose output the model was trained on
                            (9 for RVC v1, 12 = last layer for RVC v2).
            useFinalProj:   True for RVC v1 (256-dim), False for RVC v2 (768-dim).
        """
        with torch.inference_mode():
            n_layers = int(embOutputLayer) if (embOutputLayer and self.honorOutputLayer) else None
            hidden = self._run(feats.to(self.dev), n_layers)
            if useFinalProj and self.model.final_proj is not None:
                return self.model.final_proj(hidden[0]).unsqueeze(0)
            return hidden
