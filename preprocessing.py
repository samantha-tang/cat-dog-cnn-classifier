import os
from PIL import Image
import math
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import torch

CAT_DIR = "cat"
DOG_DIR = "dog"
DATA_DIR = "data"
TRANSFORM_DIR = "transform"
JPEG_EXT = ".jpg"
UNDERSCORE = "_"
DOT = "."
BASE_DIR = os.path.abspath(os.getcwd())
MIN_SIZE = 64

def file_sort(file):
    filename = os.fsdecode(file)
    return int(filename.split(DOT)[0].split(UNDERSCORE)[0])

def transform_image(file):
    with Image.open(file) as im:
        max_size = math.ceil(max(im.size)/(min(im.size)/MIN_SIZE))
        if im.size[0] > im.size[1]:
            size = max_size, MIN_SIZE
            im.thumbnail(size, resample=Image.LANCZOS)
            area = (math.floor((max_size-MIN_SIZE)/2), 0, math.floor((max_size+MIN_SIZE)/2), MIN_SIZE)
        else:
            size = MIN_SIZE, max_size
            im.thumbnail(size, resample=Image.LANCZOS)
            area = (0, math.floor((max_size-MIN_SIZE)/2), MIN_SIZE, math.floor((max_size+MIN_SIZE)/2))
        im = im.crop(area)
        return im

def initialise_tensors():
    data = []
    directories = [CAT_DIR, DOG_DIR]
    for i in range(len(directories)):
        directory = directories[i]
        dir_path = os.path.join(DATA_DIR, directory)
        tf_dir = os.path.join(BASE_DIR, DATA_DIR, TRANSFORM_DIR, directory)
        files = [os.fsdecode(x) for x in os.listdir(os.fsencode(dir_path)) if os.path.splitext(os.fsdecode(x))[0].isdecimal()]
        files.sort(key=file_sort)
        for file in files[:3000]:
            if not file.endswith(JPEG_EXT):
                continue
            export = os.path.splitext(file)[0] + UNDERSCORE + "tf" + JPEG_EXT
            filepath = os.path.join(dir_path, file)
            try:
                im = transform_image(filepath)
            except:
                continue
            im.convert("L").save(export, "JPEG")
            os.replace(os.path.join(BASE_DIR, export), os.path.join(tf_dir, export))
        for image in os.listdir(os.fsencode(tf_dir)):
            try:
                im = Image.open(os.path.join(tf_dir, os.fsdecode(image)))
            except:
                continue
            if i:
                label = "Dog"
            else:
                label = "Cat"
            im_data = list(im.getdata())
            if len(im_data) != MIN_SIZE*MIN_SIZE:
                continue
            im_data.append(label)
            data.append(im_data)
    columns = [f"Px_{str(i)}" for i in list(range(1,MIN_SIZE*MIN_SIZE+1))]
    columns.append("Label")
    df = pd.DataFrame(data=data, columns=columns)

    # Encode the datasets from categorical to numerical
    X = df.copy()
    X = X.sample(frac=1)
    lb = LabelEncoder()
    y = lb.fit_transform(X["Label"])
    X.drop(columns=["Label"], inplace=True)
    scaler = MinMaxScaler() # Scale the data
    X_scaled = scaler.fit_transform(X)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).reshape(len(X.index), MIN_SIZE, MIN_SIZE)
    y_tensor = torch.tensor(y, dtype=torch.float32).reshape(-1,1)

    return X_tensor, y_tensor