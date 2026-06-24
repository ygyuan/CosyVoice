#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2021 Tencent Inc. (Author: Yougen Yuan).
# Apach 2.0

import argparse
import sys
import os
import json
# import pdb


#-----------------------------------------------------------------------------#
#                              UTILITY FUNCTIONS                              #
#-----------------------------------------------------------------------------#


def check_argv():
    """Check the command line arguments."""
    parser = argparse.ArgumentParser(
        description="", add_help=False)
    parser.add_argument("inputs", type=str, help="the archive filename")
    parser.add_argument("wav_scp", type=str, help="the archive filename")
    parser.add_argument("outputs", type=str, help="the archive filename")
    if len(sys.argv) != 4:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


#-----------------------------------------------------------------------------#
#                                MAIN FUNCTION                                #
#-----------------------------------------------------------------------------#


def main():
    args = check_argv()
    print("Reading: ", args.inputs)

    utt2wav = {}
    for line in open(args.wav_scp, mode="r", encoding="utf-8"):
        line = line.split("\n")[0].split()
        utt2wav[line[0]] = line[1]
    print("utt2wav has the size of %d" % len(utt2wav))

    with open(args.outputs, mode="w", encoding="utf-8") as fout:
        with open(args.inputs, mode='r') as f:
            tts_data = json.load(f)
        for utt, contents in tts_data.items():
            promote_wav = utt2wav[utt]
            # pdb.set_trace()
            if isinstance(contents, list):
                for index, tts_text in enumerate(contents):
                    tts_key = '{}_{}'.format(utts, index)
                    fout.write("|".join([tts_key, tts_text, promote_wav])+"\n")
            elif isinstance(contents, dict):
                for tts_key, tts_texts in contents.items():
                    fout.write("|".join([tts_key, tts_texts[0], promote_wav])+"\n")
            else:
                print("invalid format: ", contents)

if __name__ == "__main__":
    main()
