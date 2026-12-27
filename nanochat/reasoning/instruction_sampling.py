"""Bounded device-side greedy sampling for ISN. Graph replay covers sampling only."""

import torch
from nanochat.gpu_profiles.inference_graph import InferenceCUDAGraph


def sample(logits, transitions, state):
    peak, token = logits.float().max(dim=0)
    following = transitions[token.view(1), state[:1]].long()[0]
    valid = torch.isfinite(peak)
    content = valid & (following < 8)
    length = state[1] + content
    status = torch.where(valid, following.clamp_min(7), 11)
    status = torch.where(content & (length == state[4]), 12, status)
    # [UTF-8 DFA, valid content length, phase, active, capacity, finish status]
    updated = torch.stack((following, length, state[2], (status == 7).long(), state[4], status))
    return token, updated, status.byte()


class GraphSample:
    """One stream owns static inputs. Each replay returns independent request state."""

    def __init__(self, transitions):
        self.transitions = transitions
        self.graph = None

    def __call__(self, logits, transitions, state):
        stream = torch.cuda.current_stream(logits.device)
        if self.graph is None:
            self.stream = stream
            # Static inputs are overwritten even when a later request uses no_grad.
            with torch.inference_mode(False), torch.no_grad():
                self.logits = torch.empty_like(logits)
                self.state = torch.empty_like(state)
            self.logits.copy_(logits)
            self.state.copy_(state)
            graph = InferenceCUDAGraph()
            capture_stream = torch.cuda.Stream(device=logits.device)
            capture_stream.wait_stream(stream)
            with torch.cuda.stream(capture_stream), torch.no_grad():
                sample(self.logits, self.transitions, self.state)
            with torch.cuda.graph(graph, stream=capture_stream), torch.no_grad():
                self.outputs = sample(self.logits, self.transitions, self.state)
            stream.wait_stream(capture_stream)
            self.graph = graph
        if stream != self.stream or transitions is not self.transitions:
            raise ValueError("ISN sampling graph belongs to another stream or tokenizer")
        self.logits.copy_(logits)
        self.state.copy_(state)
        self.graph.replay()
        token, updated, status = self.outputs
        # token and status are consumed on this stream before the next forward.
        # The independent DFA/counters must survive interleaved requests.
        return token, updated.clone(), status
