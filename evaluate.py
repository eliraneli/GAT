import torch
import torch.nn as nn
import numpy as np
from sionna.phy.fec.ldpc.decoding import LDPCBPDecoder
import scipy.sparse as sp

class Evaluator:
    def __init__(self, gat_model, static_model, environment):
        self.gat_model = gat_model
        self.static_model = static_model
        self.env = environment
        
        self.gat_opt = torch.optim.Adam(self.gat_model.parameters(), lr=0.001)
        self.static_opt = torch.optim.Adam(self.static_model.parameters(), lr=0.001)
        self.criterion = nn.BCEWithLogitsLoss()
        self.classical_decoder = LDPCBPDecoder(sp.csr_matrix(self.env.pcm), num_iter=10, algo="min-sum")

    def train_step(self, batch_size, snr_list):
        self.gat_model.train()
        self.static_model.train()
        total_loss = 0
        
        for snr in snr_list:
            llrs, true_cw, _, _ = self.env.generate_batch(batch_size, snr)
            targets = 1.0 - true_cw.float()
            
            self.gat_opt.zero_grad()
            gat_outs = self.gat_model(llrs)
            loss_gat = sum((t + 1) * self.criterion(out, targets) for t, out in enumerate(gat_outs))
            loss_gat.backward()
            self.gat_opt.step()
            total_loss += loss_gat.item()
            
            self.static_opt.zero_grad()
            static_outs = self.static_model(llrs)
            loss_static = sum((t + 1) * self.criterion(out, targets) for t, out in enumerate(static_outs))
            loss_static.backward()
            self.static_opt.step()
            
        return total_loss / len(snr_list)

    def evaluate_all(self, test_batches, batch_size, snrs):
        self.gat_model.eval()
        self.static_model.eval()
        metrics = {
            "SNR": [],
            "BP_FER": [], "Static_NBP_FER": [], "Our_GAT_FER": [],
            "BP_BER": [], "Static_NBP_BER": [], "Our_GAT_BER": []
        }
        
        with torch.no_grad():
            for snr in snrs:
                fer_bp, fer_static, fer_gat = 0, 0, 0
                ber_bp, ber_static, ber_gat = 0, 0, 0
                
                total_frames = test_batches * batch_size
                total_bits = total_frames * self.env.k
                
                for _ in range(test_batches):
                    llrs, true_cw, _, _ = self.env.generate_batch(batch_size, snr)
                    info_targets = true_cw[:, :self.env.k]
                    
                    # 1. Classical Min-Sum BP
                    bp_out = torch.tensor(np.array(self.classical_decoder(-llrs.cpu().numpy())))
                    bp_dec = (bp_out > 0).float()[:, :self.env.k]
                    bp_diff = (bp_dec != info_targets)
                    fer_bp += torch.sum(torch.any(bp_diff, dim=1)).item()
                    ber_bp += torch.sum(bp_diff).item()
                    
                    # 2. Static Neural BP
                    st_out = self.static_model(llrs)[-1]
                    st_dec = (st_out < 0).float()[:, :self.env.k]
                    st_diff = (st_dec != info_targets)
                    fer_static += torch.sum(torch.any(st_diff, dim=1)).item()
                    ber_static += torch.sum(st_diff).item()
                    
                    # 3. Our Pure GAT Decoder
                    gt_out = self.gat_model(llrs)[-1]
                    gt_dec = (gt_out < 0).float()[:, :self.env.k]
                    gt_diff = (gt_dec != info_targets)
                    fer_gat += torch.sum(torch.any(gt_diff, dim=1)).item()
                    ber_gat += torch.sum(gt_diff).item()
                    
                metrics["SNR"].append(float(snr))
                
                # Append Frame Error Rates
                metrics["BP_FER"].append(fer_bp / total_frames)
                metrics["Static_NBP_FER"].append(fer_static / total_frames)
                metrics["Our_GAT_FER"].append(fer_gat / total_frames)
                
                # Append Bit Error Rates
                metrics["BP_BER"].append(ber_bp / total_bits)
                metrics["Static_NBP_BER"].append(ber_static / total_bits)
                metrics["Our_GAT_BER"].append(ber_gat / total_bits)
                
                print(
                    f"SNR: {snr:.1f} dB | "
                    f"Our GAT FER: {metrics['Our_GAT_FER'][-1]:.4e} | "
                    f"Our GAT BER: {metrics['Our_GAT_BER'][-1]:.4e}"
                )
                
        return metrics