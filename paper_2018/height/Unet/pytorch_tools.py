import torch
import numpy as np


from collections import OrderedDict
# workaround for RuntimeError: received 0 items of ancdata
torch.multiprocessing.set_sharing_strategy('file_system')


def add(num1, num2):
    return num1 + num2


def detach_all(contain):
    if isinstance(contain, dict):
        ret = {}
        for k, v in contain.items():
            if hasattr(v, 'grad_fn') and v.grad_fn:
                ret[k] = v.detach()
            else:
                ret[k] = v
    return ret


def to_numpy(contain):
    if isinstance(contain, (list,tuple,map)):
        return [i.cpu().numpy() if isinstance(i, torch.Tensor) else i for i in contain ]
    if isinstance(contain, torch.Tensor):
        return contain.cpu().numpy()
    return np.array(contain)


def to_cpu(contain):
    if isinstance(contain, (list,tuple,map)):
        return [i.cpu() for i in contain if isinstance(i, torch.Tensor)]


def make_log(pre,loc,*args):
    '''pre is the prefix string, e.g. 't_'; loc should always be locals()'''
    d = OrderedDict()
    for i in args:
        for k,v in loc.items():
            if i is v:
                d[pre+k] = v
                break
    return d


def dict_to_device(dictionary, device):
    for key, value in dictionary.items():
        if type(dictionary[key]) is not str:
            dictionary[key] = dictionary[key].to(device)
    return dictionary


def dicts_to_device(dictionary_list, device):
    for i in range(len(dictionary_list)):
        dictionary_list[i] = dict_to_device(dictionary_list[i], device)
    return dictionary_list
