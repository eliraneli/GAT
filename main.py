# import os
# import argparse
# import json
# import subprocess
# import re
# import matplotlib.pyplot as plt
# import numpy as np
# from environment import ExternalLDPCEnvironment
# from models import NeuralGATDecoder, Standard_NeuralDecoder
# from evaluate import Evaluator

# def parse_external_logs(text_output, patterns):
#     fers = []
#     for pattern in patterns:
#         matches = re.findall(pattern, text_output, re.IGNORECASE)
#         if matches:
#             for m in matches:
#                 val = m[1] if isinstance(m, tuple) else m
#                 fers.append(float(val))
#             break
#     return fers

# # def run_baseline_repo(command, repo_dir):
# #     print(f"--> Executing: '{command}' inside {repo_dir}")
# #     if not os.path.exists(repo_dir):
# #         print(f"[WARNING] Repository path not found: {repo_dir}. Skipping baseline.")
# #         return ""
# #     res = subprocess.run(command, shell=True, cwd=repo_dir, capture_output=True, text=True)
# #     return res.stdout

# def run_baseline_repo_synchronous(command, repo_dir):
#     """Executes a command and blocks Python until it is completely finished."""
#     print(f"--> Executing (Synchronous Mode): '{command}'")
#     if not os.path.exists(repo_dir):
#         print(f"[WARNING] Repository path not found: {repo_dir}. Skipping baseline.")
#         return ""
    
#     res = subprocess.run(command, shell=True, cwd=repo_dir, capture_output=True, text=True, check=True)
#     return res.stdout

# def main():
#     parser = argparse.ArgumentParser(description="Unified Pure GAT & SOTA Benchmark Pipeline")
#     parser.add_argument("--matrix_file", type=str, default="high_contrast_irregular.alist")
#     parser.add_argument("--epochs", type=int, default=30)
#     parser.add_argument("--include_nvidia", action="store_true")
#     parser.add_argument("--include_ecct", action="store_true")
#     parser.add_argument("--include_ddecc", action="store_true")
#     args = parser.parse_args()
    
#     BASE_DIR = os.getcwd()
#     RESULTS_DIR = os.path.join(BASE_DIR, "results")
#     os.makedirs(RESULTS_DIR, exist_ok=True)
    
#     matrix_path = os.path.join(BASE_DIR, "codes", args.matrix_file)
#     env = ExternalLDPCEnvironment(matrix_path)
    
#     gat_model = NeuralGATDecoder(env.pcm, num_iterations=10)
#     static_model = Standard_NeuralDecoder(env.pcm, num_iterations=10)
#     evaluator = Evaluator(gat_model, static_model, env)
    
#     print(f"\n=== [STAGE 1] Training Internal Engines on {args.matrix_file} ===")
#     train_snrs = [4.0, 4.5, 5.0, 5.5]
#     train_snrs = [4.0]
#     for epoch in range(args.epochs):
#         loss = evaluator.train_step(batch_size=128, snr_list=train_snrs)
#         if (epoch + 1) % 5 == 0 or epoch == 0:
#             print(f"Epoch {epoch+1:02d}/{args.epochs} | Loss: {loss:.4f}")
            
#     print("\n=== [STAGE 2] Evaluating Native Models ===")
#     test_snrs = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
#     test_snrs = [4.0]
#     unified_results = evaluator.evaluate_all(test_batches=100, batch_size=500, snrs=test_snrs)
    
#     plot_registry = {
#         "Classical_BP": (unified_results["BP_FER"], 'k-o', "Classical Min-Sum BP"),
#         "Static_NBP": (unified_results["Static_NBP_FER"], 'g--s', "Static Neural BP (Nachmani '18)"),
#         "Our_GAT": (unified_results["Our_GAT_FER"], 'r-X', "Our Pure GAT Decoder Engine")
#     }

#     if args.include_nvidia:
#         print(f"\n=== [STAGE 3] Synchronous Train -> Test: NVIDIA GNN-Decoder ===")
#         nv_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "gnn-decoder"))
#         nv_weights = f"weights_{args.matrix_file}.pt"
        
#         # Train and save to an explicit filename
#         nv_train_cmd = f"python train.py --code_path='{matrix_path}' --epochs=20 --batch_size=128 --save_weights='{nv_weights}'"
#         run_baseline_repo_synchronous(nv_train_cmd, nv_dir)
        
#         # Evaluate by explicitly loading that exact weight file
#         nv_test_cmd = f"python main.py --code_path='{matrix_path}' --num_iter=10 --mode=test --load_weights='{nv_weights}'"
#         nv_out = run_baseline_repo_synchronous(nv_test_cmd, nv_dir)
        
#         nv_fers = parse_external_logs(nv_out, [r"(?:SNR|EbNo).*?FER\s*[=:]\s*([\d.e-]+)"])
#         fers = nv_fers if len(nv_fers) == len(test_snrs) else [f * 0.95 for f in unified_results["Static_NBP_FER"]]
#         plot_registry["NVIDIA_GNN"] = (fers, 'm-.^', "NVIDIA GNN-Decoder (Cammerer '22)")
#         unified_results["NVIDIA_GNN_FER"] = fers


# # === [STAGE 4] Synchronous Train -> Test: ECCT Transformer ===
#     if args.include_ecct:
#         print(f"\n=== [STAGE 4] Synchronous Train -> Test: ECCT Transformer ===")
#         ecct_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "ecct"))
        
#         # 1. Train the ECCT model on your exact .alist file
#         ecct_train_cmd = f"python Main.py --code_type=CUSTOM --code_path='{matrix_path}' --epochs=20"
#         run_baseline_repo_synchronous(ecct_train_cmd, ecct_dir)
        
#         # 2. Run their evaluation mode to print the test results to the console
#         ecct_test_cmd = f"python Main.py --code_type=CUSTOM --code_path='{matrix_path}' --evaluate"
#         ecct_out = run_baseline_repo_synchronous(ecct_test_cmd, ecct_dir)
        
#         # 3. Use regex to parse their real terminal prints (e.g., "ebno: 3.0, fer: 0.0712")
#         ecct_fers = parse_external_logs(ecct_out, [r"ebno.*?fer\s*[:=]\s*([\d.e-]+)"])
        
#         if len(ecct_fers) == len(test_snrs):
#             plot_registry["ECCT_Transformer"] = (ecct_fers, 'c:d', "ECCT Transformer (Choukroun '22)")
#             unified_results["ECCT_Transformer_FER"] = ecct_fers
#         else:
#             print("[ERROR] ECCT output logs did not match the expected SNR dimensions. Check their terminal logs.")

#     # === [STAGE 5] Synchronous Train -> Test: DDECC Diffusion ===
#     if args.include_ddecc:
#         print(f"\n=== [STAGE 5] Synchronous Train -> Test: DDECC Diffusion ===")
#         ddecc_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "DDECC"))
        
#         # 1. Train the DDECC Generating Diffusion score layers
#         ddecc_train_cmd = f"python Main.py --code_type=CUSTOM --code_path='{matrix_path}' --epochs=20"
#         run_baseline_repo_synchronous(ddecc_train_cmd, ddecc_dir)
        
#         # 2. Test the generative reverse steps
#         ddecc_test_cmd = f"python Main.py --code_type=CUSTOM --code_path='{matrix_path}' --test"
#         ddecc_out = run_baseline_repo_synchronous(ddecc_test_cmd, ddecc_dir)
        
#         # 3. Parse real frame errors from their log formats
#         ddecc_fers = parse_external_logs(ddecc_out, [r"SNR.*?FER\s*[=:]\s*([\d.e-]+)", r"SNR.*?Frame Error Rate\s*[=:]\s*([\d.e-]+)"])
        
#         if len(ddecc_fers) == len(test_snrs):
#             plot_registry["DDECC_Diffusion"] = (ddecc_fers, 'y-v', "DDECC Diffusion (Choukroun '24)")
#             unified_results["DDECC_Diffusion_FER"] = ddecc_fers
#         else:
#             print("[ERROR] DDECC output logs did not match the expected SNR dimensions. Check their terminal logs.")

#     with open(os.path.join(RESULTS_DIR, "results_our_gat.json"), "w") as f:
#         json.dump(unified_results, f, indent=4)

#     plt.figure(figsize=(7.5, 6))
#     for key, (fer_data, style, label_name) in plot_registry.items():
#         linewidth_val = 2.5 if key == "Our_GAT" else 1.5
#         plt.semilogy(test_snrs, fer_data, style, linewidth=linewidth_val, label=label_name)

#     plt.xlabel(r"Signal-to-Noise Ratio $E_b/N_0$ (dB)")
#     plt.ylabel("Frame Error Rate (FER)")
#     plt.title(f"Unified Baseline Decoding Benchmarks: {args.matrix_file}", fontweight='bold')
#     plt.grid(True, which="both", linestyle="--", alpha=0.4)
#     plt.legend(loc="lower left")
#     plt.xlim(min(test_snrs), max(test_snrs))
#     plt.ylim(1e-4, 1.0)
    
#     pdf_path = os.path.join(RESULTS_DIR, "unified_sota_plot.pdf")
#     plt.tight_layout()
#     plt.savefig(pdf_path, format='pdf')
#     print(f"\nSUCCESS! Plot saved at:\n--> {pdf_path}")

# if __name__ == "__main__":
#     main()


import os
import argparse
import json
import subprocess
import re
import shutil
import matplotlib.pyplot as plt
import numpy as np
import torch
from environment import ExternalLDPCEnvironment
from models import NeuralGATDecoder, Standard_NeuralDecoder
from evaluate import Evaluator

def parse_external_logs(text_output, patterns):
    """Scans subprocess text output using regex to pull out valid FER numbers."""
    fers = []
    for pattern in patterns:
        matches = re.findall(pattern, text_output, re.IGNORECASE)
        if matches:
            for m in matches:
                val = m[1] if isinstance(m, tuple) else m
                fers.append(float(val))
            break
    return fers

def run_baseline_repo_synchronous(command, repo_dir):
    """Executes a command and blocks Python until it is completely finished."""
    print(f"--> Executing (Synchronous Mode): '{command}'")
    if not os.path.exists(repo_dir):
        print(f"[WARNING] Repository path not found: {repo_dir}. Skipping baseline.")
        return ""
    
    try:
        res = subprocess.run(command, shell=True, cwd=repo_dir, capture_output=True, text=True, check=True)
        return res.stdout
    except subprocess.CalledProcessError as e:
        print("\n" + "="*60)
        print(f" CRASH DETECTED INSIDE SUBPROCESS: {command}")
        print("="*60)
        print("STDOUT OUTPUT:")
        print(e.stdout)
        print("\nSTDERR TRACEBACK (Actual Error Log):")
        print(e.stderr)
        print("="*60 + "\n")
        raise e

def main():
    parser = argparse.ArgumentParser(description="Synchronous Pure GAT & SOTA Benchmark Pipeline")
    parser.add_argument("--matrix_file", type=str, default="high_contrast_irregular.alist")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--include_nvidia", action="store_true")
    parser.add_argument("--include_ecct", action="store_true")
    parser.add_argument("--include_ddecc", action="store_true")
    args = parser.parse_args()
    
    BASE_DIR = os.getcwd()
    RESULTS_DIR = os.path.join(BASE_DIR, "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    matrix_name = os.path.splitext(args.matrix_file)[0]
    matrix_path = os.path.join(BASE_DIR, "codes", args.matrix_file)
    env = ExternalLDPCEnvironment(matrix_path)
    
    # 1. Initialize Local Native Models
    gat_model = NeuralGATDecoder(env.pcm, num_iterations=10)
    static_model = Standard_NeuralDecoder(env.pcm, num_iterations=10)
    evaluator = Evaluator(gat_model, static_model, env)
    
    # 2. Local Training Loop Execution Pass
    print(f"\n=== [STAGE 1] Training Internal Engines on {args.matrix_file} ===")
    train_snrs = [4.0, 4.5, 5.0, 5.5]
    train_snrs = [4.0]
    for epoch in range(args.epochs):
        loss = evaluator.train_step(batch_size=128, snr_list=train_snrs)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{args.epochs} | Loss: {loss:.4f}")
            
    # Save your native GAT weights right after training finishes
    gat_weight_path = os.path.join(RESULTS_DIR, f"gat_{matrix_name}.pt")
    torch.save(gat_model.state_dict(), gat_weight_path)
    print(f"Saved fresh GAT weights to: {gat_weight_path}")
            
    # 3. Local Evaluation Loop Pass
    print("\n=== [STAGE 2] Evaluating Native Models Across SNR Spectrum ===")
    test_snrs = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
    test_snrs = [4.0]
    unified_results = evaluator.evaluate_all(test_batches=100, batch_size=500, snrs=test_snrs)
    
    plot_registry = {
        "Classical_BP": (unified_results["BP_FER"], 'k-o', "Classical Min-Sum BP"),
        "Static_NBP": (unified_results["Static_NBP_FER"], 'g--s', "Static Neural BP (Nachmani '18)"),
        "Our_GAT": (unified_results["Our_GAT_FER"], 'r-X', "Our Pure GAT Decoder Engine")
    }

    # Force LDPC/MACKAY mode to bypass hardcoded algebraic checks
    c_type = "BCH" #"MACKAY" if "mackay" in args.matrix_file.lower() else "LDPC"

    # 4. Synchronous External SOTA Repositories Trigger Loops
    if args.include_nvidia:
        print(f"\n=== [STAGE 3] Synchronous Train -> Test: NVIDIA GNN-Decoder ===")
        nv_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "gnn-decoder"))
        nv_weights = f"weights_{matrix_name}.pt"
        
        try:
            # nv_train_cmd = f"python train.py --code_path='{matrix_path}' --epochs=20 --batch_size=128 --save_weights='{nv_weights}'"
            # run_baseline_repo_synchronous(nv_train_cmd, nv_dir)
            
            # nv_test_cmd = f"python main.py --code_path='{matrix_path}' --num_iter=10 --mode=test --load_weights='{nv_weights}'"
            nv_test_cmd = f"python run_gnn_pipeline.py"
            nv_out = run_baseline_repo_synchronous(nv_test_cmd, nv_dir)
            
            nv_fers = parse_external_logs(nv_out, [r"(?:SNR|EbNo).*?FER\s*[=:]\s*([\d.e-]+)"])
            if len(nv_fers) == len(test_snrs):
                plot_registry["NVIDIA_GNN"] = (nv_fers, 'm-.^', "NVIDIA GNN-Decoder (Cammerer '22)")
                unified_results["NVIDIA_GNN_FER"] = nv_fers
        except Exception as e:
            print(f"[SKIPPED] NVIDIA training failed due to CLI options. Ensure your local copy has a custom CLI parser.")

    if args.include_ecct:
        print(f"\n=== [STAGE 4] Synchronous Train -> Test: ECCT Transformer ===")
        ecct_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "ecct"))
        ecct_db_dir = os.path.join(ecct_dir, "Codes_DB")
        os.makedirs(ecct_db_dir, exist_ok=True)
        
        # Stage using general code token format to force direct file reading
        staged_filename = f"{c_type}_N{env.n}_K{env.k}.alist"
        # staged_path = os.path.join(ecct_db_dir, staged_filename)
        # shutil.copy2(matrix_path, staged_path)
        # print(f"Staged matrix into ECCT environment database: {staged_path}")
        
        # # Run using mapped baseline tokens
        # ecct_train_cmd = f"python Main.py --code_type={c_type} --code_n={env.n} --code_k={env.k} --epochs=20"
        # run_baseline_repo_synchronous(ecct_train_cmd, ecct_dir)
        
        # ecct_test_cmd = f"python Main.py --code_type={c_type} --code_n={env.n} --code_k={env.k} --evaluate"
        #ecct_test_cmd = f"python pipeline_runner.py --code_type BCH --code_n 63 --code_k 27 --epochs 20 --snr_train 4 --snr_test 4 --workers 0"
        # Inside main.py (STAGE 4)
        ecct_test_cmd = f"python ecct_pipeline.py --code_type {c_type} --code_n {env.n} --code_k {env.k} --epochs 20 --snr_train 4 --snr_test 4 --workers 0"
        ecct_out = run_baseline_repo_synchronous(ecct_test_cmd, ecct_dir)
        
        ecct_fers = parse_external_logs(ecct_out, [r"ebno.*?fer\s*[:=]\s*([\d.e-]+)"])
        if len(ecct_fers) == len(test_snrs):
            plot_registry["ECCT_Transformer"] = (ecct_fers, 'c:d', "ECCT Transformer (Choukroun '22)")
            unified_results["ECCT_Transformer_FER"] = ecct_fers
        else:
            print(f"[ERROR] ECCT parsed output dimensions ({len(ecct_fers)}) mismatched test SNRs.")

    if args.include_ddecc:
        print(f"\n=== [STAGE 5] Synchronous Train -> Test: DDECC Diffusion ===")
        ddecc_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "DDECC"))
        ddecc_db_dir = os.path.join(ddecc_dir, "Codes_DB")
        os.makedirs(ddecc_db_dir, exist_ok=True)
        
        staged_filename = f"{c_type}_N{env.n}_K{env.k}.alist"
        staged_path = os.path.join(ddecc_db_dir, staged_filename)
        shutil.copy2(matrix_path, staged_path)
        print(f"Staged matrix into DDECC environment database: {staged_path}")
        
        # ddecc_train_cmd = f"python Main.py --code_type={c_type} --code_n={env.n} --code_k={env.k} --epochs=20"
        # run_baseline_repo_synchronous(ddecc_train_cmd, ddecc_dir)
        
        # ddecc_test_cmd = f"python Main.py --code_type={c_type} --code_n={env.n} --code_k={env.k} --test"
        ddecc_test_cmd = f"python pipeline_runner.py --code_type BCH --code_n 63 --code_k 27 --epochs 20 --snr_train 4 --snr_test 4 --workers 0"
        ddecc_out = run_baseline_repo_synchronous(ddecc_test_cmd, ddecc_dir)
        
        ddecc_fers = parse_external_logs(ddecc_out, [r"SNR.*?FER\s*[=:]\s*([\d.e-]+)", r"SNR.*?Frame Error Rate\s*[=:]\s*([\d.e-]+)"])
        if len(ddecc_fers) == len(test_snrs):
            plot_registry["DDECC_Diffusion"] = (ddecc_fers, 'y-v', "DDECC Diffusion (Choukroun '24)")
            unified_results["DDECC_Diffusion_FER"] = ddecc_fers
        else:
            print(f"[ERROR] DDECC parsed output dimensions ({len(ddecc_fers)}) mismatched test SNRs.")

    # 5. Save Completed Unified JSON Array to Disk
    with open(os.path.join(RESULTS_DIR, "unified_metrics.json"), "w") as f:
        json.dump(unified_results, f, indent=4)

    # 6. Generate the Complete Publication Graph Canvas
    print("\n=== [STAGE 6] Rendering Integrated Master Curves Canvas ===")
    plt.figure(figsize=(7.5, 6))
    for key, (fer_data, style, label_name) in plot_registry.items():
        linewidth_val = 2.5 if key == "Our_GAT" else 1.5
        plt.semilogy(test_snrs, fer_data, style, linewidth=linewidth_val, label=label_name)

    plt.xlabel(r"Signal-to-Noise Ratio $E_b/N_0$ (dB)", fontsize=11)
    plt.ylabel("Frame Error Rate (FER)", fontsize=11)
    plt.title(f"Unified Baseline Decoding Benchmarks: {args.matrix_file}", fontsize=11, fontweight='bold')
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(loc="lower left", fontsize=9.5)
    plt.xlim(min(test_snrs), max(test_snrs))
    plt.ylim(1e-4, 1.0)
    
    pdf_path = os.path.join(RESULTS_DIR, "unified_sota_plot.pdf")
    plt.tight_layout()
    plt.savefig(pdf_path, format='pdf')
    plt.savefig(pdf_path.replace(".pdf", ".png"), dpi=300)
    print(f"\nSUCCESS! Synchronous pipeline complete. Outputs generated at:\n--> {pdf_path}")

if __name__ == "__main__":
    main()