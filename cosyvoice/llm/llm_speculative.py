# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Dict, Optional, Callable, List, Generator
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Qwen2ForCausalLM
from torch.nn.utils.rnn import pad_sequence, unpad_sequence
from cosyvoice.utils.common import IGNORE_ID
from cosyvoice.transformer.label_smoothing_loss import LabelSmoothingLoss
from cosyvoice.utils.common import th_accuracy
from cosyvoice.utils.mask import make_pad_mask
from transformers import Qwen2Config


class TransformerLM(torch.nn.Module):
    def __init__(
            self,
            text_encoder_input_size: int,
            llm_input_size: int,
            llm_output_size: int,
            text_token_size: int,
            speech_token_size: int,
            text_encoder: torch.nn.Module,
            llm: torch.nn.Module,
            sampling: Callable,
            length_normalized_loss: bool = True,
            lsm_weight: float = 0.0,
            spk_embed_dim: int = 192,
    ):
        super().__init__()
        self.llm_input_size = llm_input_size
        self.speech_token_size = speech_token_size
        # 1. build text token inputs related modules
        self.text_embedding = torch.nn.Embedding(text_token_size, text_encoder_input_size)
        self.text_encoder = text_encoder
        self.text_encoder_affine_layer = nn.Linear(
            self.text_encoder.output_size(),
            llm_input_size
        )

        # 2. build speech token language model related modules
        self.sos_eos = 0
        self.task_id = 1
        self.llm_embedding = torch.nn.Embedding(2, llm_input_size)
        self.llm = llm
        self.llm_decoder = nn.Linear(llm_output_size, speech_token_size + 1)
        self.criterion_ce = LabelSmoothingLoss(
            size=speech_token_size + 1,
            padding_idx=IGNORE_ID,
            smoothing=lsm_weight,
            normalize_length=length_normalized_loss,
        )

        # 3. [Optional] build speech token related modules
        self.speech_embedding = torch.nn.Embedding(speech_token_size, llm_input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, llm_input_size)

        # 4. sampling method
        self.sampling = sampling

    def encode(
            self,
            text: torch.Tensor,
            text_lengths: torch.Tensor,
    ):
        encoder_out, encoder_mask = self.text_encoder(text, text_lengths, decoding_chunk_size=1, num_decoding_left_chunks=-1)
        encoder_out_lens = encoder_mask.squeeze(1).sum(1)
        encoder_out = self.text_encoder_affine_layer(encoder_out)
        return encoder_out, encoder_out_lens

    def pad_unpad_sequence(self, sos_eos_emb, embedding, text_token, text_token_len, task_id_emb, speech_token, speech_token_len):
        text_token = unpad_sequence(text_token, text_token_len.cpu(), batch_first=True)
        speech_token = unpad_sequence(speech_token, speech_token_len.cpu(), batch_first=True)
        lm_input = [torch.concat([sos_eos_emb.squeeze(dim=0), embedding[i], text_token[i], task_id_emb.squeeze(dim=0), speech_token[i]], dim=0)
                    for i in range(len(text_token))]
        lm_input_len = torch.tensor([i.size(0) for i in lm_input], dtype=torch.int32)
        lm_input = pad_sequence(lm_input, batch_first=True, padding_value=IGNORE_ID)
        return lm_input, lm_input_len

    def forward(
            self,
            batch: dict,
            device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Args:
            text: (B, L, D)
            text_lengths: (B,)
            audio: (B, T, N) or (B, T)
            audio_lengths: (B,)
        """
        text_token = batch['text_token'].to(device)
        text_token_len = batch['text_token_len'].to(device)
        speech_token = batch['speech_token'].to(device)
        speech_token_len = batch['speech_token_len'].to(device)
        embedding = batch['embedding'].to(device)

        # 1. prepare llm_target
        lm_target = [torch.tensor([IGNORE_ID] * (2 + text_token_len[i]) + speech_token[i, :speech_token_len[i]].tolist() +
                                  [self.speech_token_size]) for i in range(text_token.size(0))]
        lm_target = pad_sequence(lm_target, batch_first=True, padding_value=IGNORE_ID).to(device)

        # 1. encode text_token
        text_token = self.text_embedding(text_token)
        text_token, text_token_len = self.encode(text_token, text_token_len)

        # 2. embedding projection
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)
        embedding = embedding.unsqueeze(1)

        # 3. eos and task_id
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)

        # 4. encode speech_token
        speech_token = self.speech_embedding(speech_token)

        # 5. unpad and pad
        lm_input, lm_input_len = self.pad_unpad_sequence(sos_eos_emb, embedding, text_token, text_token_len,
                                                         task_id_emb, speech_token, speech_token_len)

        # 6. run lm forward
        lm_output, lm_output_mask = self.llm(lm_input, lm_input_len.to(device))
        logits = self.llm_decoder(lm_output)
        loss = self.criterion_ce(logits, lm_target)
        acc = th_accuracy(logits.view(-1, self.speech_token_size + 1), lm_target, ignore_label=IGNORE_ID)
        return {'loss': loss, 'acc': acc}

    def sampling_ids(
            self,
            weighted_scores: torch.Tensor,
            decoded_tokens: List,
            sampling: int,
            ignore_eos: bool = True,
    ):
        while True:
            top_ids = self.sampling(weighted_scores, decoded_tokens, sampling)
            if (not ignore_eos) or (self.speech_token_size not in top_ids):
                break
        return top_ids

    @torch.inference_mode()
    def inference(
            self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            sampling: int = 25,
            max_token_text_ratio: float = 20,
            min_token_text_ratio: float = 2,
    ) -> Generator[torch.Tensor, None, None]:
        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.text_embedding(text)

        # 1. encode text
        text, text_len = self.encode(text, text_len)

        # 2. encode embedding
        if embedding.shape[0] != 0:
            embedding = F.normalize(embedding, dim=1)
            embedding = self.spk_embed_affine_layer(embedding)
            embedding = embedding.unsqueeze(dim=1)
        else:
            embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)

        # 3. concat llm_input
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)
        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)

        # 4. cal min/max_length
        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)

        # 5. step by step decode
        out_tokens = []
        offset = 0
        att_cache, cnn_cache = torch.zeros((0, 0, 0, 0), device=lm_input.device), torch.zeros((0, 0, 0, 0), device=lm_input.device)
        for i in range(max_len):
            y_pred, att_cache, cnn_cache = self.llm.forward_chunk(lm_input, offset=offset, required_cache_size=-1,
                                                                  att_cache=att_cache, cnn_cache=cnn_cache,
                                                                  att_mask=torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]),
                                                                                                 device=lm_input.device)).to(torch.bool))
            logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
            # force continue decode first token
            if i == 0:
                logp[:, self.speech_token_size] = -float('inf')
            top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=True if i < min_len else False).item()
            if top_ids == self.speech_token_size:
                break
            # in stream mode, yield token one by one
            yield top_ids
            out_tokens.append(top_ids)
            offset += lm_input.size(1)
            lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)


class Qwen2DraftEncoder(torch.nn.Module):
    def __init__(self, draft_qwen2_config_path, pretrain_path):
        super().__init__()
        configuration = Qwen2Config.from_json_file(draft_qwen2_config_path)
        print(configuration)
        self.model = Qwen2ForCausalLM(configuration)

        full_state_dict = torch.load("{}/llm.pt".format(pretrain_path), map_location='cpu')

        # 创建新的state_dict只包含前4层decoder的参数
        filtered_state_dict = {}
        print(full_state_dict.keys())
        print("model", self.model)
        for name, param in full_state_dict.items():
            # 只保留前4层decoder的参数
            if 'model.model.layers.' in name:
                layer_idx = int(name.split('model.model.layers.')[1].split('.')[0])
                if layer_idx < configuration.num_hidden_layers:  # 只保留目标层层
                    filtered_state_dict[name.replace('llm.model.', '')] = param
            # 保留其他必要的非layer参数（如embedding层等）
            elif 'llm.model' in name:
                filtered_state_dict[name.replace('llm.model.', '')] = param
        
        # 加载筛选后的参数
        self.model.load_state_dict(filtered_state_dict, strict=True)
        # print(state_dict)
        # self.model.load_state_dict(state_dict, strict=False)
        
    def forward(self, xs, masks):
        # input_masks = masks[:, -1, :]
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=masks,
            output_hidden_states=True,
            return_dict=True
        )
        xs = outs.hidden_states[-1]  # (batch_size, sequence_length, hidden_size)
        return xs
    
    def forward_one_step(self, xs, masks, cache=None):
        input_masks = masks[:, -1, :]
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            output_hidden_states=True,
            return_dict=True,
            use_cache=True,
            past_key_values=cache,
        )
        xs = outs.hidden_states[-1]  # (batch_size, sequence_length, hidden_size)
        new_cache = outs.past_key_values
        return xs, new_cache

class Qwen2Encoder(torch.nn.Module):
    def __init__(self, pretrain_path):
        super().__init__()
        self.model = Qwen2ForCausalLM.from_pretrained(pretrain_path)

    def forward_one_step(self, xs, masks, cache=None):
        input_masks = masks[:, -1, :]
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            output_hidden_states=True,
            return_dict=True,
            use_cache=True,
            past_key_values=cache,
        )
        xs = outs.hidden_states[-1]  # (batch_size, sequence_length, hidden_size)
        new_cache = outs.past_key_values
        return xs, new_cache

    def forward_for_speculative(self, xs, masks, cache=None):
        input_masks = masks[:, -1, :]
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            output_hidden_states=True,
            return_dict=True,
            use_cache=True,
            past_key_values=cache,
        )
        xs = outs.hidden_states[-1]  # (batch_size, sequence_length, hidden_size)
        new_cache = outs.past_key_values
        hidden_state = outs.hidden_states  # tuple of (batch_size, sequence_length, hidden_size)
        return xs, new_cache, hidden_state

class Qwen2LM(torch.nn.Module):
    def __init__(
            self,
            llm_input_size: int,
            llm_output_size: int,
            speech_token_size: int,
            llm: torch.nn.Module,
            sampling: Callable,
            length_normalized_loss: bool = True,
            lsm_weight: float = 0.0,
    ):
        super().__init__()
        self.llm_input_size = llm_input_size
        self.llm_output_size = llm_output_size
        self.speech_token_size = speech_token_size

        # 2. build speech token language model related modules
        self.sos_eos = 0
        self.task_id = 1
        self.fill_token = 2

        self.llm_embedding = torch.nn.Embedding(2, llm_input_size)
        self.llm = llm
        self.llm_decoder = nn.Linear(llm_output_size, speech_token_size + 3)
        self.criterion_ce = LabelSmoothingLoss(
            size=speech_token_size + 3,
            padding_idx=IGNORE_ID,
            smoothing=lsm_weight,
            normalize_length=length_normalized_loss,
        )

        # 3. [Optional] build speech token related modules
        self.speech_embedding = torch.nn.Embedding(speech_token_size + 3, llm_input_size)

        # 4. sampling method
        self.sampling = sampling

    def sampling_ids(
            self,
            weighted_scores: torch.Tensor,
            decoded_tokens: List,
            sampling: int,
            ignore_eos: bool = True,
    ):
        while True:
            top_ids = self.sampling(weighted_scores, decoded_tokens, sampling)
            if (not ignore_eos) or (self.speech_token_size not in top_ids):
                break
        return top_ids

    @torch.inference_mode()
    def inference(
            self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            sampling: int = 25,
            max_token_text_ratio: float = 20,
            min_token_text_ratio: float = 2,
    ) -> Generator[torch.Tensor, None, None]:
        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.llm.model.model.embed_tokens(text)

        # 2. encode embedding
        embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)

        # 3. concat llm_input
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)
        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)

        # 4. cal min/max_length
        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)

        # 5. step by step decode
        out_tokens = []
        cache = None
        # for name, param in self.llm.named_parameters():
        #     print(f"Layer: {name}, Data Type: {param.dtype}")
        for i in range(max_len):
            y_pred, cache = \
                self.llm.forward_one_step(lm_input,
                masks=torch.tril(torch.ones((1, 
                                            lm_input.shape[1], 
                                            lm_input.shape[1]), 
                                            device=lm_input.device)).to(torch.bool),
                cache=cache)  # (batch_size, sequence_length, hidden_size)
            # print("output", y_pred.dtype)
            logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
            # print("logp", logp.dtype)
            top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=True if i < min_len else False).item()
            if top_ids == self.speech_token_size:
                break
            if top_ids > self.speech_token_size:
                continue
            # in stream mode, yield token one by one
            yield top_ids
            out_tokens.append(top_ids)
            lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)
            # lm_input = torch.concat([lm_input,
            #                          self.speech_embedding.weight[top_ids].reshape(1, 1, -1)], 
            #                         dim=1)

    def speculative_inference(
            self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            sampling: int = 25,
            max_token_text_ratio: float = 20,
            min_token_text_ratio: float = 2,
            small_model: torch.nn.Module = None,  # 小模型
            draft_tokens_num: int = 4  # 小模型每次预测的token数量
    ) -> Generator[torch.Tensor, None, None]:
        # 统计接受率
        accept_num = 0
        total_draft_tokens = 0
        total_compare_num = 0

        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.llm.model.model.embed_tokens(text)

        # 2. encode embedding
        embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)

        # 3. concat llm_input
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text.dtype).to(device)
        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)

        # 4. cal min/max_length
        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)

        # 5. step by step decode with speculative decoding 
        out_tokens = []
        
        # i = lm_input.shape[1] - 1
        eos_generated = False
        while len(out_tokens) < max_len:
            # 使用小模型（如果提供）进行投机预测，生成一系列draft tokens
            if small_model is not None:
                # TODO: small_cache 如何处理大小模型之间的串联，现在比较慢
                small_cache = None
                draft_input = lm_input.clone()
                prefix_len = lm_input.shape[1]
                draft_tokens_list = []
                draft_softmax_outputs = []
                for _ in range(draft_tokens_num):
                    total_draft_tokens += 1
                    # TODO: 确认一个小模型用于投机解码，这里假设是本身
                    # TODO: draft_input 需要重写，从small_model中获取
                    # 大小模型的词表要一致
                    draft_pred, small_cache = \
                        small_model.llm.forward_one_step(draft_input.cpu().half().cuda(), 
                                                        masks=torch.tril(torch.ones((1, 
                                                                                    draft_input.shape[1], 
                                                                                    draft_input.shape[1]), 
                                                                                    device=draft_input.device)).to(torch.bool),
                                                        cache=small_cache)
                    # TODO: 确认一个小模型用于投机解码，这里假设小模型是本身
                    draft_output = small_model.llm_decoder(draft_pred[:, -1])
                    draft_logp = draft_output.log_softmax(dim=-1)
                    draft_softmax_outputs.append(draft_output)
                    # draft_top_id = self.sampling_ids(draft_logp.squeeze(dim=0), draft_tokens_list, sampling, ignore_eos=True if len(out_tokens) < min_len else False).item()
                    draft_top_id = self.sampling_ids(draft_logp.squeeze(dim=0), out_tokens+draft_tokens_list, sampling, ignore_eos=True if len(out_tokens) < min_len else False).item()
                    # 小模型仅负责预测token，不需要进行停止生成的判断
                    draft_tokens_list.append(draft_top_id)
                    draft_input = self.speech_embedding.weight[draft_top_id].reshape(1, 1, -1)
                    # draft_input = torch.concat([lm_input,
                    #                      self.speech_embedding(torch.LongTensor(draft_tokens_list).unsqueeze(0).to(lm_input.device))], 
                    #                     dim=1)
                
                # 使用大模型验证小模型的预测
                cache = None
                target_lm_input = torch.concat([lm_input, 
                                                self.speech_embedding(torch.LongTensor(draft_tokens_list).unsqueeze(0).to(lm_input.device))], 
                                               dim=1)
                y_pred, cache = \
                    self.llm.forward_one_step(target_lm_input, 
                                            masks=torch.tril(torch.ones((1, 
                                                                        target_lm_input.shape[1], 
                                                                        target_lm_input.shape[1]), 
                                                                        device=target_lm_input.device)).to(torch.bool), 
                                            cache=cache)
                is_all_accpt = True
                # 验证小模型预测的token是否全部被接受
                # TODO: 做softmax还是其他norm
                # TODO: 尝试作向量的并行比较，不用for循环
                all_target_lm_decoder_output = self.llm_decoder(y_pred)
                all_target_lm_p = all_target_lm_decoder_output.softmax(dim=-1)
                for accepted_idx in range(draft_tokens_num):
                    word_idx = draft_tokens_list[accepted_idx]
                    # 采样一个小模型生成可接受的概率
                    r = torch.rand(1, device = draft_input.device)
                    # 大模型在 第 prefix_len + i 个token的预测概率，这个在 prefix_len + accepted_idx - 1 步中
                    # TODO: 找到大模型和小模型预测概率的接口
                    target_lm_p = all_target_lm_p[:, prefix_len + accepted_idx - 1, word_idx]
                    draft_lm_p = draft_softmax_outputs[accepted_idx].softmax(dim=-1)[-1, word_idx]
                    # r 小于大模型与小模型预测概率的比值，则接受小模型预测的token
                    total_compare_num += 1
                    if r < min(1, (target_lm_p / draft_lm_p).item()):
                        accept_num += 1
                        # 接受当前token需要判断是否已经解码到EOS
                        if word_idx == self.speech_token_size:
                            draft_tokens_list = draft_tokens_list[:accepted_idx]
                            eos_generated = True
                            break
                        if word_idx > self.speech_token_size:
                            continue
                    else:
                        is_all_accpt = False
                        draft_tokens_list = draft_tokens_list[:accepted_idx]
                        # TODO: 拒绝时，根据新的分布采样一个词
                        # https://github.com/feifeibear/LLMSpeculativeSampling/blob/main/sampling/speculative_sampling.py
                        # 新的分布
                        while True:
                            new_token_p = all_target_lm_p[:, prefix_len + accepted_idx - 1, :] - draft_softmax_outputs[accepted_idx][-1, :]  
                            new_token_p_max = torch.where(new_token_p > 0, new_token_p, torch.zeros_like(new_token_p))
                            new_token_p_max_sum = torch.sum(new_token_p_max, dim=-1, keepdim=True) 
                            new_token_p = new_token_p_max / new_token_p_max_sum
                            # 采样, TODO: 采样方式的细致探究，这个已解码词用当前draft还是所有已解码词
                            # next_token_id = self.sampling_ids(new_token_p.squeeze(dim=0), draft_tokens_list[:accepted_idx], sampling, ignore_eos=True if len(out_tokens) - draft_tokens_num + accepted_idx< min_len else False).item()
                            next_token_id = self.sampling_ids(new_token_p.squeeze(dim=0), out_tokens+draft_tokens_list[:accepted_idx], sampling, ignore_eos=True if len(out_tokens) - draft_tokens_num + accepted_idx< min_len else False).item()
                            
                            if next_token_id == self.speech_token_size:
                                eos_generated = True
                                break
                            if next_token_id > self.speech_token_size:
                                continue
                            
                            draft_tokens_list.append(next_token_id)
                            break
                        break
                
                # 如果全部被接受，使用大模型预测下一个token
                if is_all_accpt and not eos_generated:
                    while True:
                        logp = all_target_lm_decoder_output[:, -1].log_softmax(dim=-1)
                        # logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
                        # top_id = self.sampling_ids(logp.squeeze(dim=0), draft_tokens_list, sampling, ignore_eos=True if len(out_tokens) < min_len else False).item()
                        top_id = self.sampling_ids(logp.squeeze(dim=0), out_tokens+draft_tokens_list, sampling, ignore_eos=True if len(out_tokens) < min_len else False).item()
                        
                        if top_id == self.speech_token_size:
                            eos_generated = True
                            break
                        if top_id > self.speech_token_size:
                            continue
                        draft_tokens_list.append(top_id)
                        break
                
                # 这里还未解码完成，需要更新模型的输入
                # TODO: 小模型需要全量重新计算 prefix (lm_input) 吗？
                # 这样实际上增加了计算量（但小模型计算量小可忽略？）
                lm_input = torch.concat([lm_input,
                                         self.speech_embedding(torch.LongTensor(draft_tokens_list).unsqueeze(0).to(lm_input.device))], 
                                        dim=1)
                out_tokens.extend(draft_tokens_list)
                if eos_generated:
                    break
            else:
                raise NotImplementedError
        print("total_compare_num: ", total_compare_num, " total_draft_tokens: ", total_draft_tokens)
        print("accepted_num: ", accept_num)
        print("比较时的接受率：", accept_num / total_compare_num)
        print("draft token的利用率：", accept_num / total_draft_tokens)
        print(len(out_tokens))
        return out_tokens
                
    def forward(
            self,
            batch: dict,
            device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Args:
            text: (B, L, D)
            text_lengths: (B,)
            audio: (B, T, N) or (B, T)
            audio_lengths: (B,)
        """
        text_token = batch['text_token'].to(device)
        text_token_len = batch['text_token_len'].to(device)
        speech_token = batch['speech_token'].to(device)
        speech_token_len = batch['speech_token_len'].to(device)
        embedding = batch['embedding'].to(device)

        # 1. prepare llm_target
        # cosyvoice 2 应该 1 个特殊 token 吧
        lm_target = [torch.tensor([IGNORE_ID] * (1 + text_token_len[i]) + speech_token[i, :speech_token_len[i]].tolist() +
                                  [self.speech_token_size] + [IGNORE_ID]) for i in range(text_token.size(0))
        lm_target = pad_sequence(lm_target, batch_first=True, padding_value=IGNORE_ID).to(device)

        # 1. encode text_token
        text_token = self.llm.model.model.embed_tokens(text_token)

        # 2. embedding projection
        embedding = torch.zeros(1, 0, self.llm_input_size, dtype=text_token.dtype).to(device)

        # 3. eos and task_id
        sos_eos_emb = self.llm_embedding.weight[self.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[self.task_id].reshape(1, 1, -1)

        # 4. encode speech_token
        speech_token = self.speech_embedding(speech_token)

        # 5. unpad and pad
        lm_input, lm_input_len = self.pad_unpad_sequence(sos_eos_emb, embedding, text_token, text_token_len,
                                                         task_id_emb, speech_token, speech_token_len)
        # 6. run lm forward
        # 根据 lm_input, lm_input_len 生成 mask
        lm_mask = ~make_pad_mask(lm_input_len.to(device), lm_input.size(1))  # (B, T)

        y_pred = self.llm(lm_input, lm_mask)
        logits = self.llm_decoder(y_pred)
        loss = self.criterion_ce(logits, lm_target)
        acc = th_accuracy(logits.view(-1, self.speech_token_size + 3), lm_target, ignore_label=IGNORE_ID)
        return {'loss': loss, 'acc': acc}

    def pad_unpad_sequence(self, sos_eos_emb, embedding, text_token, text_token_len, task_id_emb, speech_token, speech_token_len):
        text_token = unpad_sequence(text_token, text_token_len.cpu(), batch_first=True)
        speech_token = unpad_sequence(speech_token, speech_token_len.cpu(), batch_first=True)
        lm_input = [torch.concat([sos_eos_emb.squeeze(dim=0), embedding.squeeze(dim=0), text_token[i], task_id_emb.squeeze(dim=0), speech_token[i], sos_eos_emb.squeeze(dim=0)], dim=0)
                    for i in range(len(text_token))]
        lm_input_len = torch.tensor([i.size(0) for i in lm_input], dtype=torch.int32)
        lm_input = pad_sequence(lm_input, batch_first=True, padding_value=IGNORE_ID)
        return lm_input, lm_input_len
