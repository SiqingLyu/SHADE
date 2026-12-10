import copy
from models.Season_Unet import SEASON_UNET


def get_model(model_dict):
    name = model_dict["model"]["arch"]
    model = _get_model_instance(name)
    param_dict = copy.deepcopy(model_dict)
    # param_dict.pop("arch")

    if name == "SEASON_UNET":
        model = model(param_dict)
    return model


def _get_model_instance(name):
    try:
        return {
            "SEASON_UNET": SEASON_UNET
        }[name]
    except:
        raise ("Model {} not available".format(name))
