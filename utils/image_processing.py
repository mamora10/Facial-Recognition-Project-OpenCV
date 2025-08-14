def load_image(image_path):
    from PIL import Image
    return Image.open(image_path)

def resize_image(image, size):
    return image.resize(size)

def convert_to_rgb(image):
    return image.convert("RGB")