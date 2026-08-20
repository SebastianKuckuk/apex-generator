import math

from node.kernel import PseudoKernel

from util import *


class AbstractApplication:
    def __init__(self, backend, app, sizes, parameters, kernels):
        self.backend = backend
        self.app = app.name
        self.cla_names = cla_names(app)
        self.cla_defaults = [cla_default(d) for d in app.default_parameters]
        self.sizes = sizes

        if parameters is None:
            self.parameters = []
        elif isinstance(parameters, list):
            self.parameters = parameters
        else:
            self.parameters = [parameters]

        if isinstance(kernels, list):
            self.kernels = kernels
        else:
            self.kernels = [kernels]

        self.fields = sorted({f for k in self.kernels for f in k.reads + k.writes}, key=lambda f: f.name)

    def generate(self):
        pass

    def kernelDecls(self):
        return newline.join(kernel.generate() for kernel in self.kernels if not isinstance(kernel, PseudoKernel))

    def fieldAllocates(self):
        code = newline.join(f.h_declare() + newline + f.h_allocate() for f in self.fields)
        code_device = newline.join(f.d_declare() + newline + f.d_allocate() for f in self.fields if f.has_device_ptr)

        return code + (2 * newline + code_device if 0 != len(code_device) else '')

    def fieldFrees(self):
        code_device = newline.join(f.d_free() for f in self.fields if f.has_device_ptr)
        code = newline.join(f.h_free() for f in self.fields)

        return (code_device + 2 * newline if 0 != len(code_device) else '') + code

    def toDeviceCopies(self):
        copies = [f.copyToDevice() for f in self.fields]
        code = newline.join([c for c in copies if c is not None])

        return (newline + code + newline if '' != code else '')

    def toHostCopies(self):
        copies = [f.copyToHost() for f in self.fields]
        code = newline.join([c for c in copies if c is not None])

        return (code + 2 * newline if '' != code else '')

    def synchronize(self):
        code = self.backend.synchronize()

        return (code + newline if code is not None else '')

    def mainStart(self):
        # variables to be read from the command line, their C++ types, their names and their default values - all in the same order
        variables = ['tpeName', *[s.name for s in self.sizes], *[p.name for p in self.parameters], 'nItWarmUp', 'nIt']
        types = ['std::string', *[s.tpe for s in self.sizes], *[p.tpe for p in self.parameters], 'size_t', 'size_t']

        declarations = newline.join(f'{tpe} {variable} = cla.get<{tpe}>("{name}", {default});'
                                   for variable, tpe, name, default in zip(variables, types, self.cla_names, self.cla_defaults))

        return \
            f'template<typename tpe>{newline}' + \
            f'inline int realMain(const CLA &cla) {"{"}{newline}' + \
            declarations + newline + \
            f'cla.warnUnreadParameters();{newline}'

    def mainAllocateAndInit(self):
        size_list = ', '.join(f'{s}' for s in self.sizes)
        field_list = ', '.join(f.name for f in self.fields) + (', ' if len(self.fields) > 0 else '')
        
        param_list = ', ' + ', '.join(f'{p}' for p in self.parameters) if len(self.parameters) > 0 else ''

        return \
            self.fieldAllocates() + newline + \
            newline + \
            f'// init{newline}' + \
            f'init{self.app.title().replace("-", "")}<tpe>({field_list}{size_list}{param_list});{newline}' + \
            self.toDeviceCopies()

    def mainMiddle(self):
        total_size = f'{math.prod(self.sizes)}'

        num_flop = sum(k.num_flop for k in self.kernels)
        num_byte = ' + '.join(f'sizeof({f.tpe})' for k in self.kernels for f in k.reads + k.writes)
        if not num_byte:
            num_byte = '0'

        return \
            f'// warm-up{newline}' + \
            f'for (size_t i = 0; i < nItWarmUp; ++i) {"{"}{newline}' + \
            newline.join(k.launch() for k in self.kernels) + newline + \
            f'{"}"}{newline}' + \
            self.synchronize() + \
            newline + \
            f'// measurement{newline}' + \
            f'auto start = std::chrono::steady_clock::now();{newline}' + \
            newline + \
            f'for (size_t i = 0; i < nIt; ++i) {"{"}{newline}' + \
            newline.join(k.launch() for k in self.kernels) + newline + \
            f'{"}"}{newline}' + \
            self.synchronize() + \
            newline + \
            f'auto end = std::chrono::steady_clock::now();{newline}' + \
            newline + \
            f'printStats<tpe>(end - start, nIt, {total_size}, tpeName, {num_byte}, {num_flop});{newline}'

    def mainEnd(self):
        size_list = ', '.join(f'{s}' for s in self.sizes) + (', ' if len(self.sizes) > 0 else '')
        field_list = ', '.join(f.name for f in self.fields) + (', ' if len(self.fields) > 0 else '')

        if len(self.parameters) > 0:
            param_list = ', ' + ', '.join(f'{p}' for p in self.parameters)
        else:
            param_list = ''

        return self.toHostCopies() + \
            f'// check solution{newline}' + \
            f'checkSolution{self.app.title().replace("-", "")}<tpe>({field_list}{size_list}nIt + nItWarmUp{param_list});{newline}' + \
            newline + \
            self.fieldFrees() + newline + \
            newline + \
            f'return 0;{newline}' + \
            f'{"}"}{newline}'

    def mainWrapper(self):
        types = ['int', 'long', 'float', 'double']

        switch = newline.join(f'if ("{tpe}" == tpeName){newline}return realMain<{tpe}>(cla);'
                              for tpe in types)

        body = \
            f'const CLA cla(argc, argv);{newline}' + \
            f'const std::string tpeName = cla.get<std::string>("type", "double");{newline}' + \
            f'{newline}' + \
            switch + newline + \
            newline + \
            f'std::cout << "Invalid type specification (" << tpeName << "); supported types are" << std::endl;{newline}' + \
            f'std::cout << "  {", ".join(types)}" << std::endl;{newline}' + \
            f'return -1;{newline}'

        return \
            f'int main(int argc, char *argv[]) {"{"}{newline}' + \
            body + newline + \
            f'{"}"}{newline}'
