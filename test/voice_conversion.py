#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2021 Tencent Inc. (Author: Yougen Yuan).
# Apach 2.0

import argparse
import sys
import os

from cosyvoice.cli.cosyvoice_debug import CosyVoice
from cosyvoice.utils.file_utils import load_wav
import torchaudio


#-----------------------------------------------------------------------------#
#                              UTILITY FUNCTIONS                              #
#-----------------------------------------------------------------------------#


def check_argv():
    """Check the command line arguments."""
    parser = argparse.ArgumentParser(
        description="", add_help=False)
    parser.add_argument("input_wav", type=str, help="the archive filename")
    parser.add_argument("ref_wav", type=str, help="the archive filename")
    parser.add_argument("output_wav", type=str, help="the archive filename")
    parser.add_argument("--model_type", type=str, default="libtorch", choices=["pytorch", "libtorch", "onnx"], help="the archive filename")
    if len(sys.argv) < 4:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


#-----------------------------------------------------------------------------#
#                                MAIN FUNCTION                                #
#-----------------------------------------------------------------------------#


def main():
    args = check_argv()
    print("Reading: ", args.input_wav)

    if args.model_type == "libtorch":
        cosyvoice = CosyVoice('/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/CosyVoice/pretrained_models/CosyVoice-300M-25Hz', load_jit=True)
    elif args.model_type == "onnx":
        cosyvoice = CosyVoice('/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/CosyVoice/pretrained_models/CosyVoice-300M-25Hz', load_jit=True, load_onnx=True)
    else:
        cosyvoice = CosyVoice('/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/CosyVoice/pretrained_models/CosyVoice-300M-25Hz', load_jit=False)
    input_sr = 16000
    output_sr = 22050
    source_speech_16k = load_wav(args.input_wav, input_sr)
    prompt_speech_16k = load_wav(args.ref_wav, input_sr)

    for j in cosyvoice.inference_vc(source_speech_16k, prompt_speech_16k, stream=False):
        torchaudio.save(args.output_wav, j['tts_speech'], output_sr)

if __name__ == "__main__":
    main()
