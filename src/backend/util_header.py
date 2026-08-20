from backend.backend import Backend
from backend.base import Base

from node.application import AbstractApplication
from node.variable import Variable

from util import *


class UtilHeader(Base):
    name = 'Util'
    short_name = 'util'

    file_extension = 'h'

    @classmethod
    def generate_check_kernel(cls, app, fields, sizes, parameters, it_space, expected, to_compare):
        check = f'''\
            if ((tpe)({expected}) != {to_compare}) {'{'}
            std::cerr << "{app.name_as_postfix} check failed for element " << {' << ", " << '.join(str(i[0]) for i in it_space)} << " (expected " << {expected} << " but got " << {to_compare} << ")" << std::endl;
            return;
        {'}'}'''
        return cls.Kernel(f'checkSolution{app.name_as_postfix}', [*sizes, Variable('nIt', 'size_t'), *parameters], fields, [], it_space, check)


    class Application(AbstractApplication):
        def __init__(self, backend, app, sizes, parameters, kernels):
            super().__init__(backend, app, sizes, parameters, kernels)

        def generate(self):
            return f'#pragma once{newline}{newline}' + \
                (f'#include "../../util.h"{newline}' if Backend.genToApex else f'#include "../../../util.h"{newline}') + \
                2 * newline + \
                self.kernelDecls()
