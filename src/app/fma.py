from backend.util_header import UtilHeader

from node.assignment import Assignment
from node.variable import Variable

from util import *


class FMA:
    name = 'fma'
    name_as_postfix = name.title().replace("-", "")
    group = 'benchmark'
    metric = 'compute'
    default_type = 'float'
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

        data = backend.Field('data', 'tpe', sizes)

        if backend == UtilHeader:
            kernels = [
                backend.Kernel(f'init{cls.name_as_postfix}', [*sizes, *parameters], [], [data], it_space, Assignment(data.access(iterators), '(tpe)1'), num_flop=0),
                backend.generate_check_kernel(cls, [data], sizes, parameters, it_space, '(tpe)1', data.access(iterators))
            ]

        else:
            kernels = [
                backend.Kernel(cls.name, sizes + parameters, [], [data], it_space,
                                f'tpe a = (tpe)0.5, b = (tpe)1;{newline}' +
                                f'// dummy op to prevent compiler from solving loop analytically{newline}' +
                                f'if (1 == nx) {"{"}{newline}' +
                                f'auto tmp = b; b = a; a = tmp;{newline}' +
                                f'{"}"}{newline}' +
                                newline +
                                f'{Assignment("tpe acc", data.access(iterators))}{newline}' +
                                newline +
                                f'for (int r = 0; r < {n_rep}; ++r){newline}' +
                                f'acc = a * acc + b;{newline}' +
                                newline +
                                f'// dummy check to prevent compiler from eliminating loop{newline}' +
                                f'if ((tpe)0 == acc)' +
                                f'    {Assignment(data.access(iterators), "acc")}',
                                num_flop=2 * n_rep)
            ]

        return backend.Application(backend, cls, sizes, parameters, kernels)

    @classmethod
    def sizes_to_bench(cls):
        return sorted([*{*[int(pow(2, 0.1 * i)) for i in range(1_0, 20_0 + 1, 1)]}])

    @classmethod
    def params_to_bench(cls):
        # nRep
        return [[64 * 1024]]
