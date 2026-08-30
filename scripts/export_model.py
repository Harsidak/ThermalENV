import argparse
import torch
import os
from stable_baselines3 import PPO, A2C
from thermal_env import ThermalEnv

def export_to_onnx(model_path, algo, output_path):
    print(f"Loading model from {model_path}...")
    
    # Load Model
    if algo.upper() == "PPO":
        model = PPO.load(model_path)
    elif algo.upper() == "A2C":
        model = A2C.load(model_path)
    else:
        raise ValueError("Unknown algorithm")

    # Create dummy observation for tracing
    env = ThermalEnv()
    obs, _ = env.reset()
    # SB3 models expect a batch dimension
    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

    print("Exporting to ONNX...")
    model.policy.to("cpu")
    
    # Export the policy network (actor)
    torch.onnx.export(
        model.policy,
        obs_tensor,
        output_path,
        opset_version=11,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    
    print(f"Model exported to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to model file (zip)")
    parser.add_argument("--algo", type=str, default="PPO", help="Algorithm used")
    parser.add_argument("--output", type=str, default="hvac_model.onnx", help="Output ONNX file path")
    args = parser.parse_args()
    
    export_to_onnx(args.model, args.algo, args.output)
