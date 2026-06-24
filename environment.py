import numpy as np
import torch

class ExternalLDPCEnvironment:
    """Parses standard .alist files and simulates transmission over an AWGN channel."""
    def __init__(self, alist_path):
        self.n, self.k, self.num_check_nodes, self.num_var_nodes, self.pcm, self.edge_index = self._parse_alist(alist_path)

    def _parse_alist(self, path):
        with open(path, 'r') as f:
            lines = [line.strip().split() for line in f if line.strip() and not line.strip().startswith('#')]
            
        n, m = map(int, lines[0])
        pcm = np.zeros((m, n), dtype=int)
        
        start_row = 4
        for col_idx in range(n):
            connections = list(map(int, lines[start_row + col_idx]))
            for row_idx in connections:
                if row_idx > 0: 
                    pcm[row_idx - 1, col_idx] = 1
                    
        edges = np.argwhere(pcm == 1)
        edge_index = torch.tensor(edges.T, dtype=torch.long)
        
        return n, n - m, m, n, pcm, edge_index

    def generate_batch(self, batch_size, ebno_db):
        """Simulates all-zero codeword transmission over AWGN."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        true_codewords = torch.zeros((batch_size, self.n), dtype=torch.float32, device=device)
        
        rate = self.k / self.n
        snr_linear = 10 ** (ebno_db / 10.0)
        sigma = np.sqrt(1.0 / (2.0 * rate * snr_linear))
        
        transmitted = 1.0 - 2.0 * true_codewords
        noise = torch.randn_like(transmitted) * sigma
        received = transmitted + noise
        
        input_llrs = (2.0 * received) / (sigma ** 2)
        return input_llrs, true_codewords, transmitted, sigma
