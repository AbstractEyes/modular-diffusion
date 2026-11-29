"""Tiny random text models written to folders, for the tests of ``capture.text_side`` and the response screen: a causal
language model (a small Llama configuration) and a T5 encoder, each with a word-level fast tokenizer built here, so
nothing is fetched."""
import os

WORDS = ("a an the of on in to next beside left right top large small wooden box dog cat car chair kite bench clock lamp "
         "vase table umbrella bicycle sitting that is there red blue green white black yellow orange purple gray "
         "picture shows one line photo").split()


def word_tokenizer(eos: bool):
    """A fast tokenizer of whole words and single punctuation marks; ``eos`` appends </s> to every text."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    special = ["<pad>", "<unk>", "</s>", "<s>"]
    vocab = {w: i for i, w in enumerate(special + list(WORDS) + list(".,:;!?") + [w.capitalize() for w in WORDS])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    if eos:
        tok.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="</s>",
                                   bos_token="<s>")


def causal_lm_folder(folder: str, seed: int = 0) -> str:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    os.makedirs(folder, exist_ok=True)
    tok = word_tokenizer(eos=False)
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128, pad_token_id=0)
    LlamaForCausalLM(cfg).save_pretrained(folder)
    tok.save_pretrained(folder)
    return folder


def t5_folder(folder: str, seed: int = 0) -> str:
    import torch
    from transformers import T5Config, T5EncoderModel
    os.makedirs(folder, exist_ok=True)
    tok = word_tokenizer(eos=True)
    torch.manual_seed(seed)
    cfg = T5Config(vocab_size=len(tok), d_model=16, d_kv=8, d_ff=32, num_layers=2, num_heads=2, pad_token_id=0,
                   eos_token_id=2, decoder_start_token_id=0)
    T5EncoderModel(cfg).save_pretrained(folder)
    tok.save_pretrained(folder)
    return folder
