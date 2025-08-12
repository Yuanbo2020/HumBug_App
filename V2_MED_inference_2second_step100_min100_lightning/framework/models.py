import torch, math
import torch.nn as nn
import torch.nn.functional as F
import framework.config as config
import numpy as np
from torchlibrosa.stft import Spectrogram, LogmelFilterBank
import pickle
import pytorch_lightning as pl

import numbers
from numpy.lib.stride_tricks import as_strided

def Yuanbo_view_as_windows(arr_in, window_shape, step=1):
    # -- basic checks on arguments
    if not isinstance(arr_in, np.ndarray):
        raise TypeError("`arr_in` must be a numpy ndarray")

    ndim = arr_in.ndim

    if isinstance(window_shape, numbers.Number):
        window_shape = (window_shape,) * ndim
    if not (len(window_shape) == ndim):
        raise ValueError("`window_shape` is incompatible with `arr_in.shape`")

    if isinstance(step, numbers.Number):
        if step < 1:
            raise ValueError("`step` must be >= 1")
        step = (step,) * ndim
    if len(step) != ndim:
        raise ValueError("`step` is incompatible with `arr_in.shape`")

    arr_shape = np.array(arr_in.shape)
    window_shape = np.array(window_shape, dtype=arr_shape.dtype)

    if ((arr_shape - window_shape) < 0).any():
        raise ValueError("`window_shape` is too large")
    if ((window_shape - 1) < 0).any():
        raise ValueError("`window_shape` is too small")

    # -- build rolling window view
    slices = tuple(slice(None, None, st) for st in step)
    window_strides = np.array(arr_in.strides)

    indexing_strides = arr_in[slices].strides
    win_indices_shape = (((np.array(arr_in.shape) - np.array(window_shape))// np.array(step)) + 1)
    new_shape = tuple(list(win_indices_shape) + list(window_shape))
    strides = tuple(list(indexing_strides) + list(window_strides))
    arr_out = as_strided(arr_in, shape=new_shape, strides=strides)

    return arr_out

#

def move_data_to_gpu(x, cuda, using_float=False):
    if using_float:
        x = torch.Tensor(x)
    else:
        if 'float' in str(x.dtype):
            x = torch.Tensor(x)

        elif 'int' in str(x.dtype):
            x = torch.LongTensor(x)

        else:
            raise Exception("Error!")

    # if cuda:
    #     x = x.cuda()

    return x

def init_layer(layer):
    if layer.weight.ndimension() == 4:
        (n_out, n_in, height, width) = layer.weight.size()
        n = n_in * height * width

    elif layer.weight.ndimension() == 2:
        (n_out, n) = layer.weight.size()

    std = math.sqrt(2. / n)
    scale = std * math.sqrt(3.)
    layer.weight.data.uniform_(-scale, scale)

    if layer.bias is not None:
        layer.bias.data.fill_(0.)


def init_bn(bn):
    """Initialize a Batchnorm layer. """

    bn.bias.data.fill_(0.)
    bn.weight.data.fill_(1.)


# ----------------------------------------------------------------------------------------------------------------------

class ConvBlock_single_layer(pl.LightningModule):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3), padding=(1, 1)):

        super(ConvBlock_single_layer, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=in_channels,
                               out_channels=out_channels,
                               kernel_size=kernel_size, stride=(1, 1),
                               padding=padding, bias=False)

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.init_weights()

    def init_weights(self):

        init_layer(self.conv1)
        init_bn(self.bn1)

    def forward(self, input, pool_size=(2, 2), pool_type='avg'):

        x = input
        x = F.relu_(self.bn1(self.conv1(x)))
        if pool_type == 'max':
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == 'avg':
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == 'none':
            x = x
        else:
            raise Exception('Incorrect argument!')

        return x



class ConvBlock_dilation_single_layer(pl.LightningModule):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3), dilation=(2,2), padding=(1, 1)):

        super(ConvBlock_dilation_single_layer, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=in_channels,
                               out_channels=out_channels,
                               kernel_size=kernel_size, stride=(1, 1),
                               padding=padding, bias=False, dilation=dilation)

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.init_weights()

    def init_weights(self):

        init_layer(self.conv1)
        init_bn(self.bn1)

    def forward(self, input, pool_size=(2, 2), pool_type='avg'):

        x = input
        x = F.relu_(self.bn1(self.conv1(x)))
        if pool_type == 'max':
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == 'avg':
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == 'none':
            x = x
        else:
            raise Exception('Incorrect argument!')

        return x



def load_pickle(file):
    with open(file, 'rb') as f:
        data = pickle.load(f)
    return data


def normalize(x, normalization_mel_file):
    # print('using: ', normalization_mel_file)
    norm_pickle = load_pickle(normalization_mel_file)
    mean = norm_pickle['mean']
    std = norm_pickle['std']
    return (x - mean) / std


class MTRCNN_pad_half(pl.LightningModule):
    def __init__(self, class_num, dropout, MC_dropout, batchnormal, normalization_mel_file):

        super(MTRCNN_pad_half, self).__init__()


        self.dropout = dropout
        self.MC_dropout = MC_dropout

        self.batchnormal = batchnormal
        if batchnormal:
            self.bn0 = nn.BatchNorm2d(config.mel_bins)

        frequency_num = 6
        frequency_emb_dim = 1
        # --------------------------------------------------------------------------------------------------------
        self.conv_block1 = ConvBlock_single_layer(in_channels=1, out_channels=64)
        self.conv_block2 = ConvBlock_dilation_single_layer(in_channels=64, out_channels=128, padding=(1,1),
                                                           dilation=(2, 1))
        self.conv_block3 = ConvBlock_dilation_single_layer(in_channels=128, out_channels=256, padding=(1,1),
                                                           dilation=(3, 1))
        self.k_3_freq_to_1 = nn.Linear(frequency_num, frequency_emb_dim, bias=True)

        # -------------- kernel 5
        kernel_size = (5, 5)
        self.conv_block1_kernel_5 = ConvBlock_single_layer(in_channels=1, out_channels=64, kernel_size=kernel_size,
                                                           padding=(2,2))
        self.conv_block2_kernel_5 = ConvBlock_dilation_single_layer(in_channels=64, out_channels=128,
                                                                    kernel_size=kernel_size,
                                                       padding=(2, 2), dilation=(2, 1))
        self.conv_block3_kernel_5 = ConvBlock_dilation_single_layer(in_channels=128, out_channels=256,
                                                                    kernel_size=kernel_size,
                                                       padding=(2, 2), dilation=(3, 1))
        self.k_5_freq_to_1 = nn.Linear(frequency_num, frequency_emb_dim, bias=True)

        # -------------- kernel 7
        kernel_size = (7, 7)
        self.conv_block1_kernel_7 = ConvBlock_single_layer(in_channels=1, out_channels=64, kernel_size=kernel_size,
                                                           padding=(3, 3))
        self.conv_block2_kernel_7 = ConvBlock_dilation_single_layer(in_channels=64, out_channels=128,
                                                                    kernel_size=kernel_size,
                                                       padding=(3, 3), dilation=(2, 1))
        self.conv_block3_kernel_7 = ConvBlock_dilation_single_layer(in_channels=128, out_channels=256, kernel_size=kernel_size,
                                                       padding=(3, 3), dilation=(3, 1))
        self.k_7_freq_to_1 = nn.Linear(frequency_num, frequency_emb_dim, bias=True)

        ##################################### gnn ####################################################################


        # ----------------------------------------------------------------------------------------------------


        scene_event_embedding_dim = 512
        # embedding layers
        self.fc_embedding_event = nn.Linear(256*3, scene_event_embedding_dim, bias=True)
        # -----------------------------------------------------------------------------------------------------------

        self.fc_final = nn.Linear(scene_event_embedding_dim, class_num, bias=True)

        ##############################################################################################################
        mel_bins = 64
        sample_rate = 8000  # 16000
        fmax = int(sample_rate / 2)
        fmin = 50
        window = 'hann'
        center = True
        pad_mode = 'reflect'
        ref = 1.0
        amin = 1e-10
        top_db = None
        # window_size = 512  # 16Khz
        # hop_size = 160  # 16Khz
        window_size = int(np.floor(1024 * (sample_rate / 32000)))
        hop_size = int(np.floor(320 * (sample_rate / 32000)))  # 10ms
        # print(window_size, hop_size)  # 256 80

        # Spectrogram extractor
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size,
                                                 win_length=window_size, window=window, center=center,
                                                 pad_mode=pad_mode,
                                                 freeze_parameters=True)

        # Logmel feature extractor
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size,
                                                 n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=ref, amin=amin,
                                                 top_db=top_db,
                                                 freeze_parameters=True)
        self.normalization_mel_file = normalization_mel_file
        self.init_weight()

    def init_weight(self):
        if self.batchnormal:
            init_bn(self.bn0)

        init_layer(self.fc_embedding_event)


    def mean_max(self, x):
        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        return x

    def forward(self, x):
        """
                Input: (batch_size, data_length)"""

        x = self.spectrogram_extractor(x)  # (batch_size, 1, time_steps, freq_bins)
        x = self.logmel_extractor(x)  # (batch_size, 1, time_steps, mel_bins)
        # print(x.size())  # torch.Size([1, 1, 3386, 64])

        feat = x[0, 0].data.cpu().numpy()
        mel_feat = feat
        feat = feat.T
        feats_windowed = Yuanbo_view_as_windows(feat.T, (config.win_size, config.mel_bins), step=config.step_size)
        # print('feats_windowed: ', feats_windowed.shape)  # cpu (32, 1, 200, 64)
        x = normalize(feats_windowed[:, 0], self.normalization_mel_file)
        # print(x.shape)  # (32, 200, 64)
        x = move_data_to_gpu(x, cuda=True)[:, None]
        # print(x.size())  # torch.Size([32, 1, 200, 64])

        # '''(samples_num, feature_maps, time_steps, freq_num)'''

        if self.batchnormal:
            x = x.transpose(1, 3)
            x = self.bn0(x)
            x = x.transpose(1, 3)

        batch_x = x

        # print(x.size())  #  torch.Size([64, 1, 100, 64])
        x_k_3 = self.conv_block1(batch_x, pool_size=(2, 2), pool_type='avg')
        x_k_3 = F.dropout(x_k_3, p=0.2, training=self.training)

        x_k_3 = self.conv_block2(x_k_3, pool_size=(2, 2), pool_type='avg')
        x_k_3 = F.dropout(x_k_3, p=0.2, training=self.training)

        x_k_3 = self.conv_block3(x_k_3, pool_size=(2, 2), pool_type='avg')
        x_k_3 = F.dropout(x_k_3, p=0.2, training=self.training)
        # print('x_k_3: ', x_k_3.size())  # x_k_3:  torch.Size([64, 64, 8, 6])

        x_k_3 = self.mean_max(x_k_3)
        # print('x_k_3: ', x_k_3.size())  # x_k_3:  torch.Size([32, 64, 1])
        x_k_3_mel = F.relu_(x_k_3[:, :, 0])
        # print('x_k_3_mel: ', x_k_3_mel.size())  # x_k_3_mel:  torch.Size([64, 64])

        # kernel 5 -----------------------------------------------------------------------------------------------------
        x_k_5 = self.conv_block1_kernel_5(batch_x, pool_size=(2, 2), pool_type='avg')
        x_k_5 = F.dropout(x_k_5, p=0.2, training=self.training)
        # print(x_k_5.size())  # torch.Size([64, 16, 48, 32])

        x_k_5 = self.conv_block2_kernel_5(x_k_5, pool_size=(2, 2), pool_type='avg')
        x_k_5 = F.dropout(x_k_5, p=0.2, training=self.training)
        # print(x_k_5.size())  # torch.Size([64, 32, 20, 15])

        x_k_5 = self.conv_block3_kernel_5(x_k_5, pool_size=(2, 2), pool_type='avg')
        x_k_5 = F.dropout(x_k_5, p=0.2, training=self.training)
        # print(x_k_5.size(), '\n')  # torch.Size([64, 64, 4, 6])

        x_k_5 = self.mean_max(x_k_5)  # torch.Size([32, 64, 1])
        x_k_5_mel = F.relu_(x_k_5[:, :, 0])
        # print('x_k_5_mel: ', x_k_5_mel.size())  # torch.Size([64, 64])

        # kernel 7 -----------------------------------------------------------------------------------------------------
        x_k_7 = self.conv_block1_kernel_7(batch_x, pool_size=(2, 2), pool_type='avg')
        x_k_7 = F.dropout(x_k_7, p=0.2, training=self.training)
        # print(x_k_7.size())  # torch.Size([64, 16, 47, 32])

        x_k_7 = self.conv_block2_kernel_7(x_k_7, pool_size=(2, 2), pool_type='avg')
        x_k_7 = F.dropout(x_k_7, p=0.2, training=self.training)
        # print(x_k_7.size())  # torch.Size([64, 32, 17, 15])

        x_k_7 = self.conv_block3_kernel_7(x_k_7, pool_size=(2, 2), pool_type='avg')
        x_k_7 = F.dropout(x_k_7, p=0.2, training=self.training)
        # print(x_k_7.size(), '\n')  # torch.Size([64, 64, 2, 6])

        x_k_7 = self.mean_max(x_k_7)
        # print(x_k_7.size(), '\n')  # torch.Size([32, 64, 1])
        x_k_7_mel = F.relu_(x_k_7[:, :, 0])
        # print('x_k_7_mel: ', x_k_7_mel.size())  #torch.Size([64, 64])

        # -------------------------------------------------------------------------------------------------------------
        event_embs_log_mel = torch.cat([x_k_3_mel, x_k_5_mel,
                                        x_k_7_mel], dim=-1)
        # print(event_embs_log_mel.size())  # torch.Size([64, 192])  (node_num, batch, edge_dim)

        # -------------------------------------------------------------------------------------------------------------
        event_embeddings = F.relu_(self.fc_embedding_event(event_embs_log_mel))
        # -------------------------------------------------------------------------------------------------------------

        if self.MC_dropout:
            event = self.fc_final(F.dropout(event_embeddings, p=self.dropout))
        else:
            event = self.fc_final(F.dropout(event_embeddings, p=self.dropout, training=self.training))
        # 这里的training=True,是一直开着的，与model.eval()无关

        event = torch.sigmoid(event)

        return event, mel_feat

