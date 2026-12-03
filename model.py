"""Score constrained single-token actions using Ai2's checkpoint and forward pass."""
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from task import ACTIONS, ROOT


class Reader:
    def __init__(self, step):
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        weights = ROOT / "weights" / f"s{step}"
        self.tok = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            weights, local_files_only=True, trust_remote_code=True, dtype=torch.float32,
            attn_implementation="eager",
        ).eval().requires_grad_(False)
        self.block = self.lm.model.layers[-1]
        self.params = [self.block.self_attn.q_proj.weight, self.block.self_attn.v_proj.weight]
        for p in self.params:
            p.requires_grad_(True)
        labels = [self.tok.encode(" " + a, add_special_tokens=False) for a in ACTIONS]
        assert all(len(ids) == 1 for ids in labels), labels
        self.ids = [x[0] for x in labels]
        self.output = self.lm.lm_head.weight[self.ids].detach()

    def encode(self, texts):
        ids = [self.tok.encode(s, add_special_tokens=False) for s in texts]
        # Right-padding cannot affect earlier positions in a causal model.
        batch = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids],
                         batch_first=True, padding_value=self.lm.config.pad_token_id)
        ends = torch.tensor([len(x) - 1 for x in ids])
        return batch, ends

    def direct(self, texts):
        ids, ends = self.encode(texts)
        hidden = self.lm.model(input_ids=ids, use_cache=False).last_hidden_state
        return F.linear(hidden[torch.arange(len(ends)), ends], self.output)

    @torch.no_grad()
    def cache_inputs(self, texts):
        features = {}
        captured = []

        def capture(_module, args):
            captured.append(args[0])

        handle = self.block.register_forward_pre_hook(capture)
        try:
            for start in range(0, len(texts), 8):
                batch = texts[start:start + 8]
                ids, ends = self.encode(batch)
                self.lm.model(input_ids=ids, use_cache=False)
                hidden, = captured
                for i, (key, end) in enumerate(zip(batch, ends.tolist())):
                    features[key] = hidden[i, :end+1].clone()
                captured.clear()
        finally:
            handle.remove()
        return features

    def final_hidden(self, features, texts):
        states = [features[s] for s in texts]
        hidden = torch.nn.utils.rnn.pad_sequence(states, batch_first=True)
        length = hidden.shape[1]
        mask = torch.full((length, length), torch.finfo(hidden.dtype).min).triu(1)
        final = self.block(hidden, attention_mask=mask[None, None])
        ends = [len(x)-1 for x in states]
        return self.lm.model.norm(final[torch.arange(len(ends)), ends])

    def cached(self, features, texts):
        return F.linear(self.final_hidden(features, texts), self.output)

    @torch.no_grad()
    def check_native(self, features, texts):
        # Compare the cached scorer with full-vocabulary, unpadded official forwards.
        scores = self.cached(features, texts)
        errors = []
        for i, text in enumerate(texts):
            ids, _ = self.encode([text])
            native = self.lm(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1, self.ids]
            torch.testing.assert_close(scores[i], native, atol=3e-4, rtol=1e-5)
            errors.append((scores[i] - native).abs().max().item())
        return max(errors)
