import cv2
import yaml
import torch
import UNeXt_modules.archs as archs

from UNeXt_modules.dataset import Predict_dataset_test
from albumentations import Resize
from albumentations.core.composition import Compose
from albumentations.augmentations import transforms

def unext_init():
    with open('UNeXt_modules/models/config.yml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    model = archs.__dict__[config['arch']](config['num_classes'],
            config['input_channels'], config['deep_supervision'])
    model = model.cuda()
    model.load_state_dict(torch.load('UNeXt_modules/models/model.pth'))
    model.eval()
    return model, config


def unext(test_img, model, config):
    predict_transform = Compose([
        Resize(128, 128),
        transforms.Normalize(),
    ])
    predict_dataset = Predict_dataset_test(
        frame=test_img,
        transform=predict_transform)
    predict_loader = torch.utils.data.DataLoader(
        predict_dataset,
        shuffle=False,
        drop_last=False)
    with torch.no_grad():
        for input, meta in predict_loader:
            input = input.cuda()
            model = model.cuda()
            # compute mask
            mask = model(input)
            mask = torch.sigmoid(mask).detach().cpu().numpy()
            mask[mask >= 0.5] = 1
            mask[mask < 0.5] = 0
    torch.cuda.empty_cache()
    img_size = test_img.shape[1], test_img.shape[0]
    # print('img_size:', img_size)
    mask = mask.reshape((config['input_h'], config['input_w']))
    test_img = test_img.astype('uint8')
    mask = (mask * 255).astype('uint8')

    # mask
    mask = cv2.resize(mask, img_size)

    # ret
    ret = cv2.bitwise_and(test_img, test_img, mask=mask)

    return ret