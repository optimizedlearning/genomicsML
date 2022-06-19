
import torch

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
    def forward(ctx, x1, x2, functions):
        '''
        implements a reversible residual layer
        
        x1, x2: tensors all with the same shape
        functions: list of functions [f1,f2,...,fL] that accept and
            return tensors of the same shape as x1 and x2
            variables used in these functions should not be used
            for anything else in the computation graph.

        This will compute an invertible function with two outputs y1,L and y2,L
        where L is the length of functions:
        
        y1,1 = x1
        y2,1 = x2 + f1(x1)

        y1,2 = y1,1 + f2(y2,1)
        y2,2 = y2,1

        in general, for odd i:
        y1,i = y1,i-1
        y2,i = y2,i-1 + fi(y1,i-1)

        and for even i:
        y1,i = y1,i-1 + fi(y2,i-1)
        y2,i = y2,i-1


        Each step of this process can be inverted.
        for odd i:
        y1,i-1 = y1,i
        y2,i-1 = y2,i - fi(y1,i-1)

        and for even i:
        y2,i-1 = y2,i
        y1,i-1 = y1,i - fi(y2,i-1)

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

        with torch.no_grad():
            y1, y2 = _compute_alternating_residual(y1, y2, functions)

        ctx.save_for_backward(y1.detach(), y2.detach())
        ctx.functions = functions

        return y1, y2

    @staticmethod
    def backward(ctx, dy1, dy2):
        functions = ctx.functions
        y1, y2 = ctx.saved_tensors

        reversed_enum = list(enumerate(functions))
        reversed_enum.reverse()


        with torch.no_grad():
            for i, f in reversed_enum:
                if i%2 == 1:
                    prev_y2 = y2 - f(y1)
                    prev_y1 = y1
                else:
                    prev_y1 = y1 - f(y2)
                    prev_y2 = y2



                with torch.enable_grad():
                    prev_y1.requires_grad = True
                    prev_y2.requires_grad = True
                    if i%2 == 1:
                            recompute_y2 = prev_y2 + f(prev_y1)
                            recompute_y2.backward(dy2)
                            dy1 += prev_y1.grad

                    else:
                            recompute_y1 = prev_y1 + f(prev_y2)
                            recompute_y1.backward(dy1)
                            dy2 += prev_y2.grad

                y1 = prev_y1
                y2 = prev_y2
                y1.grad = None
                y2.grad = None
                    

        return dy1, dy2, None

def _compute_alternating_residual(y1, y2, functions):
        for i, f in enumerate(functions):
            if i%2 == 1:
                y2 = y2 + f(y1)
            else:
                y1 = y1 + f(y2)

        return y1, y2

alternating_residual = AlternatingResidualFunc.apply



if __name__ == '__main__':

    batch = 5
    dim = 5
    shape = (batch, dim)
    a = torch.randn(shape, requires_grad=True)
    b = torch.randn(shape, requires_grad=True)
    functions = [torch.nn.Linear(dim, dim, bias=False) for _ in range(10)]

    def get_values(a, b, functions, test_type):
        for m in functions:
            m.zero_grad()
        a.grad = None
        b.grad = None

        funcs_with_relus = [torch.nn.Sequential(f, torch.nn.ReLU()) for f in functions]

        if test_type=='autograd':
            residual = _compute_alternating_residual
        else:
            residual = alternating_residual

        c,d = residual(a,b, funcs_with_relus)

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
    print("all good!")
    
