"""Separate lyric semantic/emotion encoders and an EDGE FiLM denoiser per stage."""
import torch
from torch import nn
from .vendor.edge.model import DanceDecoder


class ConditionEncoder(nn.Module):
    def __init__(self, config, stage):
        super().__init__()
        self.stage = stage
        self.whiten_semantic = config.whiten_semantic
        self.use_beat_features = stage == 'completion' and config.use_beat_features
        if self.whiten_semantic:
            self.register_buffer('sem_mean', torch.zeros(config.semantic_dim))
            self.register_buffer('sem_whiten', torch.eye(config.semantic_dim))
            self.semantic_norm = nn.LayerNorm(config.semantic_dim)
        self.semantic = nn.Sequential(nn.Linear(config.semantic_dim,config.latent_dim),nn.SiLU())
        self.emotion = nn.Embedding(5,config.latent_dim)
        size = config.latent_dim*2
        if stage == 'completion':
            music_layers = []
            if config.music_layernorm:
                music_layers.append(nn.LayerNorm(config.music_dim))
            music_layers.extend([nn.Linear(config.music_dim,config.latent_dim), nn.SiLU()])
            self.music = nn.Sequential(*music_layers)
            size += config.latent_dim
            if self.use_beat_features:
                self.beat = nn.Sequential(nn.Linear(6, config.latent_dim // 2), nn.SiLU(),
                                          nn.Linear(config.latent_dim // 2, config.latent_dim), nn.SiLU())
                size += config.latent_dim
        self.fuse = nn.Sequential(nn.Linear(size,config.latent_dim),nn.SiLU(),nn.LayerNorm(config.latent_dim))

    def forward(self, semantic, emotion, music, beat_features=None):
        if self.whiten_semantic:
            semantic = self.semantic_norm((semantic-self.sem_mean) @ self.sem_whiten)
        pieces = [self.semantic(semantic), self.emotion(emotion)]
        if self.stage == 'completion':
            pieces.append(self.music(music))
            if self.use_beat_features:
                if beat_features is None:
                    beat_features = semantic.new_zeros((*semantic.shape[:-1], 6))
                pieces.append(self.beat(beat_features))
        return self.fuse(torch.cat(pieces,dim=-1))


class Denoiser(nn.Module):
    def __init__(self, config, stage):
        super().__init__()
        if stage not in {'motif','completion'}:
            raise ValueError(stage)
        self.condition = ConditionEncoder(config,stage)
        self.input = nn.Linear(config.motion_dim+1,config.motion_dim)
        self.decoder = DanceDecoder(nfeats=config.motion_dim,seq_len=config.frames,
                                   latent_dim=config.latent_dim,ff_size=config.ff_size,
                                   num_layers=config.layers,num_heads=config.heads,
                                   dropout=config.dropout,cond_feature_dim=config.latent_dim)

    def forward(self, x, timesteps, semantic, emotion, music, motif_mask, valid_mask, condition_dropout=0., beat_features=None):
        condition = self.condition(semantic,emotion,music,beat_features)
        projected = self.input(torch.cat((x,motif_mask[...,None].to(x.dtype)),dim=-1))
        return self.decoder(projected,condition,timesteps,cond_drop_prob=condition_dropout,valid_mask=valid_mask)
