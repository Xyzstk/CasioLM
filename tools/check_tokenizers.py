"""Optional comparison against the original SentencePiece or ByteLevel implementation."""
import argparse
import json
import random
import string
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tiny import compiler, architecture, tokenization


def verify(name,directory):
    folder=compiler.provision(name,directory,False)
    graph=architecture.load(folder)
    codec=tokenization.load(folder,graph)
    if codec.kind=="byte-bpe":
        from tokenizers import Tokenizer
        reference=Tokenizer.from_file(str(folder/"tokenizer.json"))
        def encode(text):
            return codec.prefix+reference.encode(text,add_special_tokens=False).ids+codec.suffix
    elif codec.kind=="sp-bpe":
        import sentencepiece
        reference=sentencepiece.SentencePieceProcessor(model_file=str(folder/f"tok{graph.shape.vocab}.model"))
        def encode(text):
            return [1]+reference.encode(text)
    elif codec.kind=="bytes":
        def encode(text):
            return codec.prefix+list(text.encode("ascii"))
    else:
        raise ValueError("Character mapping is already specified by mcu_tokenizer.json")
    rng=random.Random(909)
    alphabet=string.ascii_letters+string.digits+string.punctuation+"       "
    examples=[""," ","   ","Hello!","Once upon a time","I can't go.","We're here!","  An   extra   space  ",
              "How are you?","don't stop...","a 2b A","".join(map(chr,range(32,127)))]
    examples.extend("".join(rng.choices(alphabet,k=rng.randint(1,96))) for idx in range(512))
    for text in examples:
        expected=encode(text)
        actual=codec.encode(text)
        if actual!=expected:
            raise ValueError(f"{name} {text!r}: {actual} does not match {expected}")
    return {"model":name,"prompts":len(examples),"type":codec.kind}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=compiler.CATALOG)
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.model,args.checkpoint)))
