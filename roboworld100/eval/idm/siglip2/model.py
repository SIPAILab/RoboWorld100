"""Build the frozen-feature regression head with checkpoint-compatible parameter names."""

from roboworld100.third_party import ensure_third_party_import


def build_model(**architecture):
    ensure_third_party_import("groot-dreams", "gr00t")

    import torch
    from gr00t.model.action_head.cross_attention_dit import DiT, SelfAttentionTransformer
    from gr00t.model.action_head.flow_matching_action_head_idm import (
        CategorySpecificMLP,
        MultiEmbodimentActionEncoder,
    )
    from gr00t.model.action_head.multimodal_projector import (
        MultimodalProjector,
        MultimodalProjectorConfig,
    )
    from torch import nn

    class DeterministicIDM(nn.Module):
        def __init__(
            self,
            horizon,
            width=1024,
            vision_width=1024,
            dit_layers=8,
            mixing_layers=4,
            heads=16,
            dropout=0.2,
            num_views=6,
            action_dim=14,
            gripper_indices=(6, 13),
        ):
            super().__init__()
            self.horizon = horizon
            self.num_views = num_views
            self.action_dim = action_dim
            self.gripper_indices = tuple(gripper_indices)
            self.vision_projector = nn.Linear(vision_width, width)
            self.model = DiT(
                num_attention_heads=heads,
                attention_head_dim=width // heads,
                output_dim=width,
                num_layers=dit_layers,
                dropout=dropout,
                final_dropout=True,
                interleave_self_attention=True,
                norm_type="ada_norm",
                positional_embeddings=None,
            )
            self.vl_self_attention_model = SelfAttentionTransformer(
                num_attention_heads=heads,
                attention_head_dim=width // heads,
                num_layers=mixing_layers,
                dropout=dropout,
                final_dropout=True,
                positional_embeddings=None,
            )
            self.action_encoder = MultiEmbodimentActionEncoder(action_dim, width, 1)
            self.action_decoder = CategorySpecificMLP(1, width, width, action_dim)
            self.mm_projector = MultimodalProjector(
                MultimodalProjectorConfig(
                    hidden_size=width,
                    mm_hidden_size=width,
                    mm_projector_type="mlp_doubledownsample",
                )
            )
            self.position_embedding = nn.Embedding(1024, width)
            nn.init.normal_(self.position_embedding.weight, std=0.02)
            self.view_embedding = nn.Embedding(num_views, width)
            nn.init.normal_(self.view_embedding.weight, std=0.02)

        def context(self, features):
            b, views, patches, channels = features.shape
            if views != self.num_views or patches != 256:
                raise ValueError(f"expected {self.num_views} images with 256 SigLIP patches each")
            x = self.vision_projector(features.reshape(b * views, patches, channels))
            x = self.mm_projector(x)
            view_ids = torch.arange(views, device=x.device).repeat(b)
            x = x + self.view_embedding(view_ids)[:, None]
            x = x.reshape(b, -1, x.shape[-1])
            return self.vl_self_attention_model(x)

        def velocity(self, context, trajectory, time):
            b, h, _ = trajectory.shape
            category = torch.zeros(b, device=trajectory.device, dtype=torch.long)
            ticks = (time * 1000).long()
            actions = self.action_encoder(trajectory, ticks, category)
            actions = (
                actions + self.position_embedding(torch.arange(h, device=actions.device))[None]
            )
            hidden = self.model(
                hidden_states=actions, encoder_hidden_states=context, timestep=ticks
            )
            return self.action_decoder(hidden, category)

        def predict(self, features):
            query = torch.zeros(
                (len(features), 1, self.action_dim), device=features.device, dtype=torch.float32
            )
            time = torch.zeros(len(features), device=features.device, dtype=torch.float32)
            return self.velocity(self.context(features), query, time)

    return DeterministicIDM(**architecture)
