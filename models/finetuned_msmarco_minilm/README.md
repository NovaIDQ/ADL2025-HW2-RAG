---
tags:
- sentence-transformers
- cross-encoder
- reranker
- generated_from_trainer
- dataset_size:56
- loss:BinaryCrossEntropyLoss
base_model: cross-encoder/ms-marco-MiniLM-L-12-v2
pipeline_tag: text-ranking
library_name: sentence-transformers
---

# CrossEncoder based on cross-encoder/ms-marco-MiniLM-L-12-v2

This is a [Cross Encoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html) model finetuned from [cross-encoder/ms-marco-MiniLM-L-12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) using the [sentence-transformers](https://www.SBERT.net) library. It computes scores for pairs of texts, which can be used for text reranking and semantic search.

## Model Details

### Model Description
- **Model Type:** Cross Encoder
- **Base model:** [cross-encoder/ms-marco-MiniLM-L-12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) <!-- at revision 7b0235231ca2674cb8ca8f022859a6eba2b1c968 -->
- **Maximum Sequence Length:** 512 tokens
- **Number of Output Labels:** 1 label
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Documentation:** [Cross Encoder Documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Cross Encoders on Hugging Face](https://huggingface.co/models?library=sentence-transformers&other=cross-encoder)

### Full Model Architecture

```
CrossEncoder(
  (0): Transformer({'transformer_task': 'sequence-classification', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'logits'}}, 'module_output_name': 'scores', 'architecture': 'BertForSequenceClassification'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import CrossEncoder

# Download from the 🤗 Hub
model = CrossEncoder("cross_encoder_model_id")
# Get scores for pairs of inputs
pairs = [
    ['中国首都是哪里', '火星因其表面的氧化铁呈现红色，被称为红色星球。'],
    ['水的化学式', '光合作用是植物利用光能将二氧化碳和水转化为葡萄糖和氧气的过程。'],
    ['法国的首都是什么', '法国是欧洲西部的国家，首都是巴黎，人口约六千七百万。'],
    ['DNA是什么', '氧气占地球大气的约百分之二十一，是生命呼吸所必需的。'],
    ['哪个行星有生命', '氧气占地球大气的约百分之二十一，是生命呼吸所必需的。'],
]
scores = model.predict(pairs)
print(scores)
# [-10.5696  -6.2259  -1.693  -10.5874  -6.0795]

# Or rank different texts based on similarity to a single text
ranks = model.rank(
    '中国首都是哪里',
    [
        '火星因其表面的氧化铁呈现红色，被称为红色星球。',
        '光合作用是植物利用光能将二氧化碳和水转化为葡萄糖和氧气的过程。',
        '法国是欧洲西部的国家，首都是巴黎，人口约六千七百万。',
        '氧气占地球大气的约百分之二十一，是生命呼吸所必需的。',
        '氧气占地球大气的约百分之二十一，是生命呼吸所必需的。',
    ]
)
# [{'corpus_id': ..., 'score': ...}, {'corpus_id': ..., 'score': ...}, ...]
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 56 training samples
* Columns: <code>sentence1</code>, <code>sentence2</code>, and <code>label</code>
* Approximate statistics based on the first 56 samples:
  |          | sentence1                                                                        | sentence2                                                                          | label                                                          |
  |:---------|:---------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------|:---------------------------------------------------------------|
  | type     | string                                                                           | string                                                                             | float                                                          |
  | modality | text                                                                             | text                                                                               |                                                                |
  | details  | <ul><li>min: 6 tokens</li><li>mean: 8.62 tokens</li><li>max: 10 tokens</li></ul> | <ul><li>min: 20 tokens</li><li>mean: 26.04 tokens</li><li>max: 41 tokens</li></ul> | <ul><li>min: 0.0</li><li>mean: 0.14</li><li>max: 1.0</li></ul> |
* Samples:
  | sentence1             | sentence2                                    | label            |
  |:----------------------|:---------------------------------------------|:-----------------|
  | <code>中国首都是哪里</code>  | <code>火星因其表面的氧化铁呈现红色，被称为红色星球。</code>         | <code>0.0</code> |
  | <code>水的化学式</code>    | <code>光合作用是植物利用光能将二氧化碳和水转化为葡萄糖和氧气的过程。</code> | <code>0.0</code> |
  | <code>法国的首都是什么</code> | <code>法国是欧洲西部的国家，首都是巴黎，人口约六千七百万。</code>      | <code>0.0</code> |
* Loss: [<code>BinaryCrossEntropyLoss</code>](https://sbert.net/docs/package_reference/cross_encoder/losses.html#binarycrossentropyloss) with these parameters:
  ```json
  {
      "activation_fn": "torch.nn.modules.linear.Identity",
      "pos_weight": null
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `num_train_epochs`: 20
- `warmup_steps`: 0.1

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 8
- `num_train_epochs`: 20
- `max_steps`: -1
- `learning_rate`: 5e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0.1
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1.0
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Logs
<details><summary>Click to expand</summary>

| Epoch   | Step | Training Loss |
|:-------:|:----:|:-------------:|
| 0.1429  | 1    | 1.7196        |
| 0.2857  | 2    | 2.9906        |
| 0.4286  | 3    | 4.1722        |
| 0.5714  | 4    | 3.6728        |
| 0.7143  | 5    | 1.4708        |
| 0.8571  | 6    | 1.4630        |
| 1.0     | 7    | 0.5883        |
| 1.1429  | 8    | 0.9184        |
| 1.2857  | 9    | 1.1799        |
| 1.4286  | 10   | 0.0643        |
| 1.5714  | 11   | 0.4700        |
| 1.7143  | 12   | 0.5952        |
| 1.8571  | 13   | 0.0066        |
| 2.0     | 14   | 0.2895        |
| 2.1429  | 15   | 0.5465        |
| 2.2857  | 16   | 0.1264        |
| 2.4286  | 17   | 0.2008        |
| 2.5714  | 18   | 0.0444        |
| 2.7143  | 19   | 0.6023        |
| 2.8571  | 20   | 0.7705        |
| 3.0     | 21   | 0.4538        |
| 3.1429  | 22   | 0.0824        |
| 3.2857  | 23   | 0.1737        |
| 3.4286  | 24   | 0.2037        |
| 3.5714  | 25   | 0.2262        |
| 3.7143  | 26   | 0.3060        |
| 3.8571  | 27   | 0.1631        |
| 4.0     | 28   | 0.6533        |
| 4.1429  | 29   | 0.3590        |
| 4.2857  | 30   | 0.0868        |
| 4.4286  | 31   | 0.1384        |
| 4.5714  | 32   | 0.0294        |
| 4.7143  | 33   | 0.5589        |
| 4.8571  | 34   | 0.0279        |
| 5.0     | 35   | 0.0856        |
| 5.1429  | 36   | 0.0713        |
| 5.2857  | 37   | 0.0475        |
| 5.4286  | 38   | 0.0510        |
| 5.5714  | 39   | 0.1433        |
| 5.7143  | 40   | 0.2470        |
| 5.8571  | 41   | 0.0900        |
| 6.0     | 42   | 1.3270        |
| 6.1429  | 43   | 0.0034        |
| 6.2857  | 44   | 0.0055        |
| 6.4286  | 45   | 0.0555        |
| 6.5714  | 46   | 0.0081        |
| 6.7143  | 47   | 1.0060        |
| 6.8571  | 48   | 0.8743        |
| 7.0     | 49   | 0.7357        |
| 7.1429  | 50   | 0.0260        |
| 7.2857  | 51   | 0.0021        |
| 7.4286  | 52   | 0.0042        |
| 7.5714  | 53   | 1.1888        |
| 7.7143  | 54   | 0.0041        |
| 7.8571  | 55   | 0.1166        |
| 8.0     | 56   | 0.0382        |
| 8.1429  | 57   | 0.2512        |
| 8.2857  | 58   | 0.2614        |
| 8.4286  | 59   | 0.0008        |
| 8.5714  | 60   | 0.0173        |
| 8.7143  | 61   | 0.0069        |
| 8.8571  | 62   | 0.2448        |
| 9.0     | 63   | 0.1657        |
| 9.1429  | 64   | 0.0148        |
| 9.2857  | 65   | 0.1562        |
| 9.4286  | 66   | 0.3604        |
| 9.5714  | 67   | 0.0017        |
| 9.7143  | 68   | 0.0066        |
| 9.8571  | 69   | 0.0957        |
| 10.0    | 70   | 0.1923        |
| 10.1429 | 71   | 0.0471        |
| 10.2857 | 72   | 0.0116        |
| 10.4286 | 73   | 0.0585        |
| 10.5714 | 74   | 0.3481        |
| 10.7143 | 75   | 0.0179        |
| 10.8571 | 76   | 0.0019        |
| 11.0    | 77   | 0.0004        |
| 11.1429 | 78   | 0.0005        |
| 11.2857 | 79   | 0.0002        |
| 11.4286 | 80   | 0.3079        |
| 11.5714 | 81   | 0.0704        |
| 11.7143 | 82   | 0.0088        |
| 11.8571 | 83   | 0.6844        |
| 12.0    | 84   | 0.2144        |
| 12.1429 | 85   | 0.0169        |
| 12.2857 | 86   | 0.0343        |
| 12.4286 | 87   | 0.0205        |
| 12.5714 | 88   | 0.0001        |
| 12.7143 | 89   | 0.1808        |
| 12.8571 | 90   | 0.0206        |
| 13.0    | 91   | 0.1219        |
| 13.1429 | 92   | 0.0002        |
| 13.2857 | 93   | 0.3677        |
| 13.4286 | 94   | 0.0156        |
| 13.5714 | 95   | 0.0438        |
| 13.7143 | 96   | 0.4985        |
| 13.8571 | 97   | 0.0063        |
| 14.0    | 98   | 0.0266        |
| 14.1429 | 99   | 0.0088        |
| 14.2857 | 100  | 0.1967        |
| 14.4286 | 101  | 0.0024        |
| 14.5714 | 102  | 0.0007        |
| 14.7143 | 103  | 0.0079        |
| 14.8571 | 104  | 0.0004        |
| 15.0    | 105  | 0.1900        |
| 15.1429 | 106  | 0.0182        |
| 15.2857 | 107  | 0.0018        |
| 15.4286 | 108  | 0.0083        |
| 15.5714 | 109  | 0.0713        |
| 15.7143 | 110  | 0.0004        |
| 15.8571 | 111  | 0.0023        |
| 16.0    | 112  | 0.0002        |
| 16.1429 | 113  | 0.0002        |
| 16.2857 | 114  | 0.0115        |
| 16.4286 | 115  | 0.0002        |
| 16.5714 | 116  | 0.0019        |
| 16.7143 | 117  | 0.0247        |
| 16.8571 | 118  | 0.0036        |
| 17.0    | 119  | 0.0339        |
| 17.1429 | 120  | 0.0004        |
| 17.2857 | 121  | 0.0010        |
| 17.4286 | 122  | 0.2416        |
| 17.5714 | 123  | 0.0032        |
| 17.7143 | 124  | 0.0013        |
| 17.8571 | 125  | 0.0045        |
| 18.0    | 126  | 0.0027        |
| 18.1429 | 127  | 0.4502        |
| 18.2857 | 128  | 0.0011        |
| 18.4286 | 129  | 0.0427        |
| 18.5714 | 130  | 0.0043        |
| 18.7143 | 131  | 0.0005        |
| 18.8571 | 132  | 0.0019        |
| 19.0    | 133  | 0.0010        |
| 19.1429 | 134  | 0.0025        |
| 19.2857 | 135  | 0.0913        |
| 19.4286 | 136  | 0.0067        |
| 19.5714 | 137  | 0.0016        |
| 19.7143 | 138  | 0.0020        |
| 19.8571 | 139  | 0.0105        |
| 20.0    | 140  | 0.0085        |

</details>

### Training Time
- **Training**: 12.8 seconds

### Framework Versions
- Python: 3.12.3
- Sentence Transformers: 6.2.0
- Transformers: 5.22.1
- PyTorch: 2.13.0+cu126
- Accelerate: 1.15.0
- Datasets: 5.1.0
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker): the end-to-end guide for training or finetuning Cross Encoder (reranker) models.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video reranker models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): training multimodal Cross Encoders.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->