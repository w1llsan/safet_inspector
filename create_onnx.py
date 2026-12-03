import sys
from pathlib import Path

import torch
import onnx
from transformers import AutoModelForCausalLM


class ExportWrapper(torch.nn.Module):
    """Expose only the model logits to the ONNX exporter."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return output.logits


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 export_onnx.py <model_directory>")
        sys.exit(1)

    model_path = Path(sys.argv[1])
    output_path = Path("model.onnx")

    print(f"Loading model from: {model_path}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
    )

    model.config._experts_implementation = "eager" # fits the querit/querit model used for tests

    print(
        "MoE implementation:",
        model.config._experts_implementation
    )

    model.eval()
    model.to("cpu")

    wrapper = ExportWrapper(model)
    wrapper.eval()

    # Small dummy input: batch size 1, sequence length 8.
    input_ids = torch.randint(
        low=0,
        high=model.config.vocab_size,
        size=(1, 8),
        dtype=torch.long,
    )

    attention_mask = torch.ones_like(input_ids)

    print("Exporting ONNX graph...")

    torch.onnx.export(
        wrapper,
        (input_ids, attention_mask),
        str(output_path),

        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],

        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        },

        opset_version=17,

        # The important options:
        export_params=False,
        keep_initializers_as_inputs=True,
        do_constant_folding=False,

        # Start with the legacy exporter for this experiment.
        dynamo=False,
    )

    print("Checking generated ONNX file...")

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print(f"ONNX file successfully generated: {output_path}")
    print(f"Graph nodes: {len(onnx_model.graph.node)}")
    print(f"Graph inputs: {len(onnx_model.graph.input)}")
    print(f"Graph initializers: {len(onnx_model.graph.initializer)}")

    print("\nGraph inputs:")

    for value in onnx_model.graph.input:
        tensor_type = value.type.tensor_type
        shape = [
            dim.dim_param if dim.dim_param else dim.dim_value
            for dim in tensor_type.shape.dim
        ]
        print(f"{value.name}: {shape}")


if __name__ == "__main__":
    main()
