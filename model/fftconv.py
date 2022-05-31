import torch
import numpy as np
from torch import nn
import torch.nn.functional as F


def _paddedfft(input, kernel_size, padding='same'):
    '''produces fft of input.
    args:
        input: the tensor to fft.
        kernel_size: the size of the kernel we will be convolving with.
        padding: the type of padding to use.
    returns:
        input_f: the real fourier transform of the input, padded appropriately
        N: the order of the fourier transform (as this is not immediately visible
            from a real fourier transform, unlike the complex transform).
        padding: the padding added to both sides of input'''
    L = input.size(-1)

    # We will assume that the 'same' padding mode is desired for now, and
    # that we pad with zeros. Circular padding is actually easier...
    # This requires us to pad the beginning of the input with roughly
    # half the kernel size of zeros.
    # technically, we don't need to pad the endsince the fft function will
    # auto-pad the end for us using the parameter N, but we'll do it anyway.
    # TODO: find out if padding is an O(N) operation that copies the
    # input (seems likely). If so, can we avoid doing it?
    if padding == 'same':
        padding = [(kernel_size - 1) // 2, kernel_size - 1 - (kernel_size - 1) // 2]
    elif padding == 'valid':
        padding = [0, 0]
    elif padding == 'postfix':
        padding = [0, kernel_size - 1]
    elif padding == 'prefix':
        padding = [kernel_size - 1, 0]

    if not hasattr(padding, '__getitem__'):
        # if padding is a single number, expand to symmetric padding.
        padding = [padding, padding]
    input_pad = F.pad(input, padding)

    # if the padding is larger than the kernel size, we need to expand the
    # order of the FFT.
    N = L + max(kernel_size - 1, padding[0] + padding[1])

    # input_pad = F.pad(input, [(kernel_size-1) // 2 ,0])
    input_f = torch.fft.rfft(input_pad, N)

    return input_f, N, padding


def fftconv1d(input, weight, bias=None, padding='same'):
    L = input.size(-1)
    kernel_size = weight.size(-1)

    input_f, N, padding = _paddedfft(input, kernel_size, padding)


    # Annoyingly, convolution layers actually compute a cross-correlation
    # rather than an actual convolution. Cross-correlation is convolution
    # with a time-reversed kernel.
    # Here 'time-reversed' is NOT the same as simply writing the kernel
    # backwards: instead, the first coordinate is kept the same but the
    # rest of the kernel is reversed. Fortunately, the fourier transform of
    # a reversed kernel is the reverse of the fourier transform of the original
    # kernel. For a real-valued kernel, it turns out that the reversed fourier
    # transform is just the complex conjugate of the original transform.

    kernel_f = torch.fft.rfft(weight, N)
    # time-reverse the kernel for cross-correlation:
    rev_kernel_f = torch.conj(kernel_f)


    conv_f = torch.einsum('oi...,bi...->bo...', rev_kernel_f, input_f)


    output = torch.fft.irfft(conv_f, N)

    # now we select the parts of the convolution that we actually want.
    # If no padding is desired, we should change start and end.
    # If a stride of s is desired, we should only pick every s^th element
    # of output
    start = 0

    # following code is unnecessary if we pad both the end and the beginning
    # of input.
    # TODO: find out if it's faster not to pad the end of input.
    # if padding == 'same':
    #     end = L
    # elif padding == 'valid':
    #     end = L - kernel_size + 1
    # elif padding == 'postfix':
    #     end = L
    # elif padding == 'prefix':
    #     end = L
    # else:
    end = L - kernel_size + 1 + padding[0] + padding[1]


    output = output[:, :, start:end]

    if bias is not None:
        output = output + bias.unsqueeze(-1)

    return output


class FFTConv1d(nn.Module):
    '''Conv1d using FFT and convolution theorem.
    Currently only supports inputs of shape [B, C, L], stride 1, no padding
    or dilation.
    Should be significantly faster than pytroch conv1d for very large kernel
    sizes.'''

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
        padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros',
        device=None, dtype=None, init='normal', from_conv=None):
        super(FFTConv1d, self).__init__()

        assert init in ['normal', 'zero']

        if from_conv is None:
            if init == 'normal':
                k = groups/(in_channels * kernel_size)
            else:
                k = 0.0

            # this initialization scheme is copied from pytorch's conv1d implementation
            self.weight = nn.Parameter(np.sqrt(k) * torch.randn(out_channels, in_channels, kernel_size))
            if device is not None:
                self.weight.to(device)
            self.bias = None
            if bias:
                self.bias = nn.Parameter(np.sqrt(k) * torch.randn(out_channels))
                if device is not None:
                    self.bias.to(device)
        else:
            self.weight = from_conv.weight
            self.bias = from_conv.bias

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.gorups = groups
        self.padding_mode = padding_mode
        self.device = device
        self.dtype = dtype

        # TODO: correctly handle alternative settings of these parameters
        assert stride == 1
        assert padding_mode == 'zeros'
        assert dilation == 1
        assert groups == 1


    def forward(self, input):
        return fftconv1d(input, self.weight, self.bias, self.padding)

def multi_way_correlation(*args, normalize=True):
    '''experimental correlation function. Correlates (or "convolves" in DL lingo)
    in several different signals.'''

    assert len(args) > 1

    input_size = args[0].size(-1)


    if normalize:
        normalizer = 1.0/torch.sqrt(torch.arange(1, input_size+1))
    else:
        normalizer = torch.ones(input_size)

    accumulator = args[0]
    for input in args[1:]:
        input_f, N, _ = _paddedfft(input, input_size, padding='prefix')
        accumulator_f = torch.fft.rfft(accumulator, N)
        accumulator_f = torch.conj(accumulator_f)
        accumulator = accumulator_f*input_f

        # TODO: do we really need to jump back and forth between
        # frequency and signal domain here?
        accumulator = torch.fft.irfft(accumulator, N)[: ,:, 0:input_size]
        accumulator *= normalizer

    return accumulator




class DiagAutoCorrelation(nn.Module):
    '''experimental "triple" autocorrelation module.
    I suspect the most interesting "order" is 3: ignoring the extra convolutions,
    this corresponds to convolving the input with its autocorrelation function.
    Intuitively, this may "clean up" any periodic components in the input signal.'''
    def __init__(self, in_channels, out_channels, kernel_size, bias=True, order=3, init='normal'):
        super(DiagAutoCorrelation, self).__init__()

        self.conv_list = [FFTConv1d(in_channels, out_channels, kernel_size, bias, padding='prefix', init=init) for _ in range(order)]

    def forward(self, input):

        input_convs_list = [conv(input) for conv in self.conv_list]

        return multi_way_correlation(*input_convs_list)



# a simple test
if __name__=='__main__':

    B = 3
    C = 2
    L = 8

    O = 20
    K = 7
    x = torch.randn(B,C,L)

    def test(padding):
        conv = FFTConv1d(C, O, K, bias=True, padding=padding)

        weight = conv.weight
        bias = conv.bias

        our_conv = conv(x)

        tconv = torch.nn.Conv1d(C, O, K, bias=True, padding=padding)
        tconv.weight = weight
        tconv.bias = bias
        torch_conv = tconv(x)



        # make sure autograd doesn't throw an error...
        assert conv.weight.grad is None
        assert conv.bias.grad is None

        torch.sum(our_conv).backward()

        assert conv.weight.grad is not None
        assert conv.bias.grad is not None


        assert torch.allclose(our_conv,torch_conv, atol=1e-6)


    test(padding='same')
    test(padding='valid')
    test(padding=1)
    test(padding=5)

    # unfortunately I cannot compare the more general padding = [a,b] tuple
    # with pytorch's implementation since pytorch's conv1d doesn't actually
    # support this, even though their docs suggest that it should...
    # So, instead, we will just test a small example that can be manually
    # verified.

    x = torch.tensor([[[1,2,3,4]]]).float()
    k = torch.tensor([[[1,2]]]).float()
    b = torch.tensor([1]).float()

    padded_conv = FFTConv1d(1, 1, 2, padding=[2,1])
    padded_conv.weight = torch.nn.Parameter(k)
    padded_conv.bias = torch.nn.Parameter(b)

    answer = padded_conv(x)
    expected_answer = torch.tensor([[[1, 3, 6, 9, 12, 5]]]).float()
    assert torch.allclose(answer, expected_answer, atol=1e-6)


    # next, let us test the 'prefix' padding mode, which are not
    # available in pytorch. 'prefix' padds only the beginning of input
    # so as to produce an output of the same length (unlike 'same', which
    # attempts to pad both beginning and end of input roughly the same
    # amount).

    padded_conv = padded_conv = FFTConv1d(1, 1, 2, padding='prefix')
    padded_conv.weight = torch.nn.Parameter(k)
    padded_conv.bias = torch.nn.Parameter(b)
    answer = padded_conv(x)
    expected_answer = torch.tensor([[[3, 6, 9, 12]]]).float()
    assert torch.allclose(answer, expected_answer, atol=1e-6)

    # finally, we test 'postfix' mode, which pads the end of input:

    padded_conv = padded_conv = FFTConv1d(1, 1, 2, padding='postfix')
    padded_conv.weight = torch.nn.Parameter(k)
    padded_conv.bias = torch.nn.Parameter(b)
    answer = padded_conv(x)
    expected_answer = torch.tensor([[[6, 9, 12, 5]]]).float()
    assert torch.allclose(answer, expected_answer, atol=1e-6)



    # test that the autocorellation module at least doesn't throw an error
    # and returns the right output shape.
    # TODO make this test more detailed
    autocor = DiagAutoCorrelation(C, O, K, order=5)
    x = torch.randn(B, C, L)
    answer = autocor(x)
    assert answer.shape == torch.Size([B, O, L])


    # test multi way correlation module on specific example

    x = torch.tensor([[[1,0,1,0,1,0]]]).float()
    answer = multi_way_correlation(x,x,x, normalize=False)
    expected_answer = torch.tensor([[[3, 0, 5, 0, 6, 0]]]).float()
    assert torch.allclose(answer, expected_answer, atol=1e-6)


    print("It's working!")


