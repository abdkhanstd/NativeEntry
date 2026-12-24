"""Cuts the image encoder out of the published checkpoints of Merlin, Sybil and FMCIB, in the form that lat.encoders loads.
python -m lat.prepare_encoders merlin DIR (merlin.pt -> merlin_image.pt), sybil DIR (sybil_checkpoints.zip -> sybil_encoder.pt),
fmcib DIR (model_weights.torch -> fmcib_encoder.pt). CT-FM, VoCo, MedicalNet, Models Genesis and SuPreM are read as published."""
import io
import os
import sys
import zipfile

import torch


def cut(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def main():
    name, d = sys.argv[1:3]
    p = lambda f: os.path.join(d, f)
    if name == "merlin":
        out, sd = "merlin_image.pt", torch.load(p("merlin.pt"), map_location="cpu", weights_only=False)
        sd = {k: v for k, v in cut(sd, "encode_image.i3_resnet.").items() if not k.startswith("classifier.") and not k.startswith("contrastive_head.")}
    elif name == "sybil":  # the first of the five published models
        z = zipfile.ZipFile(p("sybil_checkpoints.zip"))
        f = "28a7cd44f5bcd3e6cc760b65c7e0d54d.ckpt"
        out, sd = "sybil_encoder.pt", cut(torch.load(io.BytesIO(z.read(f)), map_location="cpu", weights_only=False)["state_dict"], "model.image_encoder.")
    else:
        out, sd = "fmcib_encoder.pt", torch.load(p("model_weights.torch"), map_location="cpu", weights_only=False)["trunk_state_dict"]
        sd = {k: v.half() if v.dim() == 5 else v for k, v in sd.items() if not k.startswith("fc.")}  # convolutions in half precision, as in our runs
    torch.save(sd, p(out))
    print(out, len(sd), "arrays")


if __name__ == "__main__":
    main()
