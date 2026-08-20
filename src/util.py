indent = '    '
newline = '\n'
comma = ', '

dim_to_char = ['x', 'y', 'z']


def to_camel_case(name):
    parts = name.split('_')
    return parts[0] + ''.join(p[0].upper() + p[1:] if p else '' for p in parts[1:])


def cla_names(app):
    # names of the command line parameters of app, matching the order of app.default_parameters
    return ['type'] + \
        [f'n{dim_to_char[d]}' for d in range(app.dimensionality)] + \
        [to_camel_case(p) for p in app.additional_parameters] + \
        ['nItWarmUp', 'nIt']


def cla_args(app, values):
    # command line arguments of the form name=value for the given values, e.g. for invoking a binary
    return [f'{n}={v}' for n, v in zip(cla_names(app), values)]


def cla_make_args(app, values):
    # like cla_args, but with long values as shell arithmetic, e.g. nx=$$((64 * 1024 * 1024))
    # note that the doubled dollar sign is required to pass a single one on to the shell, and that
    # the shell running the recipes has to support arithmetic expansion
    def make_arg(name, value):
        factors = [f'{value}'] if isinstance(value, str) else cla_factors(value)
        return f'{name}=$$(({" * ".join(factors)}))' if len(factors) > 1 else f'{name}={factors[0]}'

    return [make_arg(n, v) for n, v in zip(cla_names(app), values)]


def cla_factors(value):
    # long multiples of 1024 are easier to read as their underlying calculation,
    # e.g. 64 * 1024 * 1024 instead of 67108864
    if not isinstance(value, int) or value <= 8 * 1024:
        return [f'{value}']

    factors = []
    remainder = value
    while 0 == remainder % 1024 and remainder > 1024:
        factors.append('1024')
        remainder //= 1024

    return [f'{remainder}', *factors]


def cla_default(value):
    # default value as C++ code
    if isinstance(value, str):
        return f'"{value}"'

    factors = cla_factors(value)

    # a plain literal would have been widened automatically, so keep the product from overflowing int
    if len(factors) > 1 and value > 2 ** 31 - 1:
        factors[0] += 'ull'

    return ' * '.join(factors)
