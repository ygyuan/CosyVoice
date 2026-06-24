#!/usr/bin/env python3
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import logging
import os
import json
from random import choice, sample

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir',
                        type=str)
    parser.add_argument('--max_num',
                        default = 10000000,
                        type=int)
    args = parser.parse_args()

    utt2wav, utt2text, utt2spk = {}, {}, {}
    with open('{}/wav.scp'.format(args.src_dir)) as f:
        for l in f:
            l = l.replace('\n', '').split()
            utt2wav[l[0]] = l[1]
    with open('{}/text'.format(args.src_dir)) as f:
        for l in f:
            l = l.replace('\n', '').split()
            utt2text[l[0]] = ' '.join(l[1:])
    with open('{}/utt2spk'.format(args.src_dir)) as f:
        for l in f:
            l = l.replace('\n', '').split()
            utt2spk[l[0]] = l[1]
    print("utt2wav: ", len(utt2wav), " utt2text: ", len(utt2text), " utt2spk: ", len(utt2spk))
    assert(len(utt2wav) == len(utt2text))

    utts = list(utt2wav.keys())
    if os.path.exists('{}/removed_utts'.format(args.src_dir)):
        for line in open('{}/removed_utts'.format(args.src_dir), mode="r", encoding="utf-8"):
            utt = line.split("\n")[0].split()[0]
            try:
                utts.remove(utt)
            except Exception as e:
                print("invalid utt: ", utt)
    max_num = min(args.max_num, len(utts))
    utts = sample(utts, max_num)
    print(" filtered_utts: ", len(utts))

    tts_text_dict = {}
    for utt in utts:
        spk = utt2spk[utt]
        if spk not in tts_text_dict:
            tts_text_dict[spk] = {}
        tts_text_dict[spk].update({utt:[utt2text[utt]]})
    tts_text_list = list(tts_text_dict.keys())
    for spk in tts_text_list:
        utts = list(tts_text_dict[spk])
        utt = choice(utts)
        tts_text_dict[utt] = tts_text_dict.pop(spk) 
    print("tts_text_dict has the size of %d" % len(tts_text_list))

    
    with open('{}/tts_text.json'.format(args.src_dir), mode="w") as fout:
        json.dump(tts_text_dict, fout, indent=2, ensure_ascii=False)

