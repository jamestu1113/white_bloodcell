import cv2
from realesrgan import RealESRGANer
from realesrgan.archs.srvgg_arch import SRVGGNetCompact

GAN_model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu')

upsampler = RealESRGANer(scale=4, model_path= 'weights/realesr-animevideov3.pth',  dni_weight=None, 
    model=GAN_model, tile=0, tile_pad=10,  pre_pad=1, half=True, gpu_id='0')



def run(image):
    output, _ = upsampler.enhance(image, outscale=1.5)
    output1, _ = upsampler.enhance(output, outscale=1.5)

    return output1




if __name__ == '__main__':
    path = r'D:\game\NKUST\LAB\DataSet\Leukocyte\CropImg\20240119\nkust_WBC_PBC_remove_82_CN_ori\train\neutrophil\20210121_38_3_0.png'
    image = cv2.imread(path)
    img = run(image)

    
    cv2.imshow('', img)
    cv2.waitKey(0)
