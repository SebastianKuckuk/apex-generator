from backend.util_header import UtilHeader

from node.assignment import Assignment
from node.kernel import PseudoKernel
from node.variable import Variable

from util import *


class SquareRoot:
    name = 'square-root'
    name_as_postfix = name.title().replace("-", "")
    group = 'benchmark'
    metric = 'compute'
    additional_parameters = ['n_rep']
    default_parameters = ['double',  # datatype
                          64,  # nx
                          64 * 1024,  # nRep
                          1, 2]  # nItWarmUp, nIt
    # default_parameters = ['double', 1024 * 1024, 64 * 1024, 1, 2]
    dimensionality = 1

    @classmethod
    def compose_app(cls, backend):
        iterators = [Variable(f'i{i}', 'size_t') for i in range(cls.dimensionality)]
        sizes = [Variable('nx', 'size_t')]
        it_space = [[i, 0, s] for i, s in zip(iterators, sizes)]

        n_rep = Variable('nRep', 'int')
        parameters = [n_rep]

        src = backend.Field('src', 'tpe', sizes)
        dest = backend.Field('dest', 'tpe', sizes)

        fields = [dest, src]

        if backend == UtilHeader:
            kernels = [
                backend.Kernel(f'init{cls.name_as_postfix}', [*sizes, *parameters], [], fields, it_space,
                                newline.join(str(a) for a in [
                                    Assignment(src.access(iterators), f'(tpe)1'),
                                    Assignment(dest.access(iterators), f'(tpe)0')]),
                                num_flop=0),
                backend.generate_check_kernel(cls, fields, sizes, parameters, it_space, '(tpe)1', src.access(iterators))
            ]

        else:
            kernels = [
                backend.Kernel(cls.name, sizes + parameters, [src], [dest], it_space,
                                f'{Assignment("tpe acc", src.access(iterators))}{newline}' +
                                newline +
                                f'for (int r = 0; r < {n_rep}; ++r){newline}' +
                                f'acc = sqrt(acc);{newline}' +
                                newline +
                                f'{Assignment(dest.access(iterators), "acc")}',
                                num_flop=n_rep),
                PseudoKernel(f'std::swap({src.d_name}, {dest.d_name});')
            ]

        return backend.Application(backend, cls, sizes, parameters, kernels)

    @classmethod
    def sizes_to_bench(cls):
        return sorted([*{*[int(pow(2, 0.1 * i)) for i in range(1_0, 25_0 + 1, 1)]}])

    @classmethod
    def params_to_bench(cls):
        # nRep
        return [[64 * 1024]]
