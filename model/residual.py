
import torch
import torch.nn.functional as F
from einops import rearrange

# TODO: make this more general!
# Ideally, we only need one function that takes x1, x2, f and returns
#
# y1 = x1
# y2 = x2 + f(x1)
#
# This function (along with swapping y1 and y2) can be composed to produce a
# long chain such as implemented below. The problem is getting this to work
# well with the autograd machinery in a way that preserves the memory benefits
# while also not requiring us to manage our own reference counting system
# or something.


class AlternatingResidualFunc(torch.autograd.Function):


    @staticmethod
    def forward(ctx, x1, x2, functions, post_funcs=None, inverse_post_funcs=None):
        '''
        implements a reversible residual layer
        
        x1, x2: tensors all with the same shape
        functions: list of functions [f1,f2,...,fL] that accept and
            return tensors of the same shape as x1 and x2
            variables used in these functions should not be used
            for anything else in the computation graph.
        post_funcs: list of functions [p1, p2, ..., pL] such that pk takes
            inputs of the same shape as fk.
        inverse_funcs: list of functions [g1, ..., gL] such that gk is the inverse 
            of pk.

        

        This will compute an invertible function with two outputs y1,L and y2,L
        where L is the length of functions:
        
        y1,1 = p1( x1 )
        y2,1 = p1( x2 + f1(x1) )

        y1,2 = p2( y1,1 + f2(y2,1) )
        y2,2 = p2( y2,1 )

        in general, for odd i:
        y1,i = pi( y1,i-1 )
        y2,i = pi( y2,i-1 + fi(y1,i-1) )

        and for even i:
        y1,i = pi( y1,i-1 + fi(y2,i-1) )
        y2,i = pi( y2,i-1 )


        Each step of this process can be inverted.
        for odd i:
        y1,i-1 = gi( y1,i )
        y2,i-1 = gi( y2,i ) - fi(y1,i-1)

        and for even i:
        y2,i-1 = gi( y2,i )
        y1,i-1 = gi( y1,i ) - fi(y2,i-1)

        The point here is that in the forward pass we only need to remember the 
        final output y1,L and y2,L in order to produce all the gradients
        in the backward pass.

        Naively, the autograd implementation will instead remember all of the
        intermediate tensors, which will dramatically increase the memory
        requirements. Instead, we will trade a time for memory by 
        recomputing the intermediate tensors during the backward pass.
        '''

        y1 = x1
        y2 = x2

        if post_funcs is None or inverse_post_funcs is None:
            assert inverse_post_funcs is None and post_funcs is None, "post_funcs and inverse_post funcs must be simultaneously None or not None."
            
            post_funcs = [lambda x: x for _ in functions]
            inverse_post_funcs = [lambda x: x for _ in functions]

        with torch.no_grad():
            y1, y2 = _compute_alternating_residual(y1, y2, functions, post_funcs)

        ctx.save_for_backward(y1.detach(), y2.detach())
        ctx.functions = functions
        ctx.post_funcs = post_funcs
        ctx.inverse_post_funcs = inverse_post_funcs

        return y1, y2

    @staticmethod
    def backward(ctx, dy1, dy2):
        functions = ctx.functions
        post_funcs = ctx.post_funcs
        inverse_post_funcs = ctx.inverse_post_funcs
        y1, y2 = ctx.saved_tensors

        reversed_enum = list(enumerate(zip(functions, post_funcs, inverse_post_funcs)))
        reversed_enum.reverse()


        with torch.no_grad():
            for i, (f, p, g) in reversed_enum:
                if i%2 == 1:
                    prev_y1 = g(y1)
                    prev_y2 = g(y2) - f(prev_y1)
                else:
                    prev_y2 = g(y2)
                    prev_y1 = g(y1) - f(prev_y2)



                with torch.enable_grad():
                    prev_y1.requires_grad = True
                    prev_y2.requires_grad = True
                    if i%2 == 1:
                            recompute_y2 = p( prev_y2 + f(prev_y1) )
                            recompute_y1 = p( prev_y1 )
                    else:
                            recompute_y1 = p( prev_y1 + f(prev_y2) )
                            recompute_y2 = p( prev_y2 )


                    recompute_y2.backward(dy2)
                    recompute_y1.backward(dy1)
                    dy1 = prev_y1.grad
                    dy2 = prev_y2.grad

                y1 = prev_y1
                y2 = prev_y2
                y1.grad = None
                y2.grad = None
                    

        return dy1, dy2, None, None, None

def _compute_alternating_residual(y1, y2, functions, post_funcs=None):
    if post_funcs is None:
        post_funcs = [lambda x: x for _ in functions]
    for i, (f, p) in enumerate(zip(functions, post_funcs)):
        if i%2 == 1:
            y2 = p( y2 + f(y1) )
            y1 = p( y1 )
        else:
            y1 = p( y1 + f(y2) )
            y2 = p( y2 )

    return y1, y2

alternating_residual = AlternatingResidualFunc.apply



def tile1d(x, f, tile_size, padding_constant=0, padding_mode='center'):
    '''
    given an input x of shape [B, ..., L] and a function f that takes inputs of
    shape [B, ..., tile_size], we break x into L/tile_size inputs of shape
    [B, ..., tile_size], apply f to each of them, and then concatenate the output
    along the last dimension. Note that the shape of the output may not
    be the same as the shape of the input if f does not return an output
    of the same shape as the input. We also assume that f treats the first dimension
    as a batch dimension.

    If tile_size does not divide L, then x will be padded or truncated to be divisible.
    padding_mode can be set to 'center', 'left', 'right', 'truncate-center', 'truncate-left' or 'truncate-right'.
    Depending on the value of padding_mode, the input x will either be padded or truncated
    at the left or right positions, or padded or truncated equally at both ends.
    If we are padding x, then x will be padded with padding_constant.

    Examples:
    
    to implement a max_pooling operation:
    def f(x):
        # x is [..., K] in shape
        m,_ = torch.max(x, dim=-1, keepdim=True) # shape is [..., 1]
        return m

    tilde1d(x, f, 10) is now a 1d max-pool of size 10.

    to implement a tiled self-attention:

    attention_layer = Attention() # some kind of attention module.
    tilde1d(x, attention_layer, 10) will now apply attention_layer to every consecutive group of 10 tokens.


    arguments:
    x: Tensor of shape [B, ..., L]
    f: function (or nn.Module etc) such that f(x) returns a Tensor.
    padding_constant: number or Tensor
    padding_mode: string, whether to pad or how to pattern the padding. Must be one of
        'truncate', 'center', 'left', 'right'

    '''

    assert padding_mode in [
        'truncate-center',
        'truncate-left',
        'truncate-right',
        'center',
        'left',
        'right'], f"unrecognized padding mode: {padding_mode}"

    *_, L = x.size()

    remainder = L % tile_size

    if 'truncate' in padding_mode:
        if 'center' in padding_mode:
            left_truncate = remainder // 2
        if 'left' in padding_mode:
            left_truncate = remainder
        if 'right' in padding_mode:
            left_truncate = 0
        
        right_truncate = L - left_truncate
        x = x[..., left_truncate:right_truncate]
    else:
        to_pad = (tile_size - remainder) % tile_size
        if 'center' in padding_mode:
            left_pad = to_pad // 2
        if 'left' in padding_mode:
            left_pad = to_pad
        if 'right' in padding_mode:
            left_pad = 0

        right_pad = to_pad - left_pad
        x = F.pad(x, (left_pad, right_pad), 'constant', padding_constant)

    *_, L = x.size()
    assert L % tile_size == 0

    num_tiles = L // tile_size

    # break into tiles, fold tile index dimension (n) into the batch dimension
    # we assume that the function f acts independently for each batch.
    x = rearrange(x, 'b ... (n t) -> (b n) ... t', n=num_tiles)

    x = f(x)

    # reassemble the tiles
    x = rearrange(x, '(b n) ... t -> b ... (n t)', n=num_tiles)

    return x




            

def test_tile():

    B = 3
    C = 2
    L = 4

    tile_size = 2

    x = torch.randn((B, C, L))

    def f(x):
        return torch.max(x, dim=-1, keepdim=True)[0]

    x_maxpool = F.max_pool1d(x, tile_size)
    x_tile = tile1d(x, f, tile_size)

    assert torch.allclose(x_maxpool, x_tile)



def test_residual():

    batch = 64
    dim = 1
    shape = (batch, dim)
    a = torch.randn(shape, requires_grad=True)
    b = torch.randn(shape, requires_grad=True)
    functions = [torch.nn.Linear(dim * 2**i, dim* 2**i, bias=False) for i in range(5)]
    post_funcs = [lambda x: rearrange(x, '(a two) b -> a (b two)', two=2) for _ in functions]
    inverse_post_funcs = [lambda x: rearrange(x, 'a (b two) -> (a two) b', two=2) for _ in functions]


    def get_values(a, b, functions, test_type):
        for m in functions:
            m.zero_grad()
        a.grad = None
        b.grad = None

        funcs_with_relus = [torch.nn.Sequential(f, torch.nn.ReLU()) for f in functions]

        if test_type=='autograd':
            residual = _compute_alternating_residual
        else:
            residual = lambda *x: alternating_residual(*x, inverse_post_funcs)

        c,d = residual(a,b, funcs_with_relus, post_funcs)

        e = torch.sum(c*d)

        e.backward()

        # print(f"{test_type} e: {e}, a grad: {a.grad}, autograd b grad: {b.grad}")
        # print(f"f[3].grad: {functions[3].weight.grad}")
        a_grad = a.grad.detach()
        b_grad = b.grad.detach()
        f_grads = [f.weight.grad.detach() for f in functions]

        return e, a_grad, b_grad, f_grads

    e_auto, da_auto, db_auto, dfuncs_auto = get_values(a, b, functions, 'autograd')
    e_space, da_space, db_space, dfuncs_space = get_values(a, b, functions, 'space efficient')


    assert torch.allclose(e_auto, e_space)
    assert torch.allclose(da_auto, da_space)
    assert torch.allclose(db_auto, db_space)
    for df_auto, df_space in zip(dfuncs_auto, dfuncs_space):
        assert torch.allclose(df_auto, df_space)


    # TODO: write code to verify memory gains that have currently only been checked manually.
    # May be easiest to do this check when a GPU is available using pytorch GPU memory
    # profiling functions.


if __name__ == '__main__':
    test_residual()
    test_tile()
    print("all good!")
    
