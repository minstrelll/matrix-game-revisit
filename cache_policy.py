"""Equal-capacity visual KV retention for the pinned universal checkpoint."""
from itertools import accumulate
from statistics import mean


def block_headings(yaw, latent_frames):
    headings = list(accumulate(yaw))
    return [mean(headings[max(0, 12 * b - 3):12 * (b + 1) - 3])
            for b in range(latent_frames // 3)]


def candidate_features(centers, block, previous):
    delta = abs(centers[block] - centers[previous])
    return [delta, (block - previous) / 4.0]


def retention_plan(yaw, latent_frames, policy, weights=None):
    if policy not in ("recent", "anchor", "action", "learned") or latent_frames % 3 or len(yaw) != 4 * latent_frames - 3:
        raise ValueError("Unsupported policy or trajectory shape")
    # A commanded heading is a proxy, measured in mouse-input units.
    centers = block_headings(yaw, latent_frames)
    kept = []
    trace = []
    first_direction = 0
    for block in range(latent_frames // 3):
        lo = max(0, 12 * block - 3)
        hi = 12 * (block + 1) - 3
        direction = sum(yaw[lo:hi])
        if not first_direction and direction:
            first_direction = direction
        preserve = False
        if len(kept) == 2:
            if policy == "anchor":
                preserve = True
            elif policy == "learned":
                if weights is None or len(weights) != 2:
                    raise ValueError("A fitted two-feature selector is required")
                scores = [sum(a * b for a, b in zip(weights, candidate_features(centers, block, i)))
                          for i in kept]
                preserve = scores[0] > scores[1]
            elif policy == "action":
                distances = [abs(centers[i] - centers[block]) for i in kept]
                # On outward travel preserve coverage. On reversal favor a similar view.
                preserve = distances[0] < distances[1] if direction * first_direction < 0 else distances[0] > distances[1]
            kept = [kept[0] if preserve else kept[1]]
        kept.append(block)
        trace.append({"block": block, "kept": list(kept), "sink_frames": 3 if preserve else 0})
    return trace


def instrument(pipeline, trace):
    import torch

    generator = pipeline.generator
    attentions = [layer.self_attn for layer in generator.model.blocks]
    if pipeline.num_frame_per_block != 3 or any(layer.local_attn_size != 6 for layer in attentions):
        raise ValueError("Expected two visual cache slots of three latent frames")
    events = []
    observed = []

    def before_generator(module, args, kwargs):
        index = kwargs["current_start"] // (3 * pipeline.frame_seq_length)
        if observed and observed[-1] == index:
            return
        if index != len(observed):
            raise RuntimeError("Unexpected generation order")
        observed.append(index)
        for layer in attentions:
            layer.sink_size = trace[index]["sink_frames"]
        if index == 0:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append(event)

    def after_decode(module, args, output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)

    handles = [generator.register_forward_pre_hook(before_generator, with_kwargs=True),
               pipeline.vae_decoder.register_forward_hook(after_decode)]
    return events, observed, handles
