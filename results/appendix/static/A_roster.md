Pretrained checkpoints used for every model (Hugging Face identifiers unless stated). No adapted weights are distributed. The adaptation pipeline stores clip × clip RDM and Gram matrices, from which adapted features are recovered (REPRODUCIBILITY.md §4).

| model                 | training paradigm                     |   params (M) | adaptation   | checkpoint                                                                       |
|:----------------------|:--------------------------------------|-------------:|:-------------|:---------------------------------------------------------------------------------|
| AST                   | Supervised/discriminative             |         86.2 | LoRA, ALLoRA | MIT/ast-finetuned-audioset-10-10-0.4593                                          |
| Audio-JEPA            | Joint-embedding and self-distillation |         85.4 | top-K        | ltuncay/Audio-JEPA, JEPA.ckpt                                                    |
| AudioMAE              | Masked modeling and reconstruction    |        111.7 | top-K        | facebookresearch/AudioMAE, pretrained.pth (ViT-B/16, README-linked Google Drive) |
| Bird-MAE              | Masked modeling and reconstruction    |         85.5 | LoRA, ALLoRA | DBD-research-group/Bird-MAE-Base                                                 |
| CLAP                  | Cross-modal contrastive               |        193.9 | LoRA, ALLoRA | laion/larger_clap_general                                                        |
| data2vec-audio        | Joint-embedding and self-distillation |         93.2 | LoRA, ALLoRA | facebook/data2vec-audio-base                                                     |
| EnCodecMAE            | Masked modeling and reconstruction    |        100.6 | frozen only  | habla-liaa/encodecmae, model ec-ec-large_st                                      |
| HuBERT                | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | facebook/hubert-large-ll60k                                                      |
| MERT                  | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | m-a-p/MERT-v1-330M                                                               |
| MMS                   | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | facebook/mms-300m                                                                |
| music2vec             | Joint-embedding and self-distillation |         93.2 | LoRA, ALLoRA | m-a-p/music2vec-v1                                                               |
| MusicFM               | Masked modeling and reconstruction    |        328.9 | top-K        | minzwon/MusicFM, pretrained_msd.pt                                               |
| PANNs (CNN14)         | Supervised/discriminative             |         81.8 | top-K        | Zenodo 3987831, Cnn14_mAP=0.431.pth                                              |
| SEW                   | Masked modeling and reconstruction    |         40.7 | LoRA, ALLoRA | asapp/sew-tiny-100k                                                              |
| UniSpeech-SAT         | Masked modeling and reconstruction    |         94.4 | LoRA, ALLoRA | microsoft/unispeech-sat-base                                                     |
| wav2vec 2.0           | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | facebook/wav2vec2-large-lv60                                                     |
| wav2vec 2.0 Conformer | Masked modeling and reconstruction    |        618.6 | LoRA, ALLoRA | facebook/wav2vec2-conformer-rel-pos-large                                        |
| WavLM                 | Masked modeling and reconstruction    |         94.4 | LoRA, ALLoRA | microsoft/wavlm-base-plus                                                        |
| Whisper               | Supervised/discriminative             |         20.6 | LoRA, ALLoRA | openai/whisper-base                                                              |