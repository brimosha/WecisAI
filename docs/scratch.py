import os, random 
from PIL import Image
import numpy as np

#learning os
print(os.getcwd()) #get cwd will prints the folder my program is running from
print(os.listdir("data")) #this will lists the elements the directory of the data folder
p = os.path.join("data", "public", "train") #os.path.join glues names together using the right slash
print(p)
print(os.path.exists(p)) #returns true or false
print(os.path.isdir(p)) #also true or false
folder = os.path.join("data", "public", "train", "glass")
files = os.listdir(folder)
print(len(files))#length
print(files[:5])# slicing to the first 5 elements
for name in files[:3]:
    print("file:", name)

#using random now
files = os.listdir(os.path.join("data", "public", "train", "glass"))
random.seed(0)# makes the "random" picks come out the same every run
print(random.choice(files)) #picks one item
print(random.sample(files, 3)) #picks 3 DIFFERENRT items

#learning PIL(pillow) for image handling
folder = os.path.join("data", "public", "train", "glass")
name = os.listdir(folder)[0]
path = os.path.join(folder, name)
img = Image.open(path)
print(path)
print(img.size)#is (width, height) in pixels.
print(img.mode)#s RGB when the picture has three colour channels (red, green, blue). L means grey, RGBA means colour plus transparency. The model needs exactly 3 channels, so later we call .convert("RGB") to force it.
img.show()

#ik what numpy does the idea here is to understand it can be used for image handling because image is nothing but a tensor(96*96*3) in this case
arr = np.array(img)
print(arr.shape)
print(arr[0, 0])#gives the RGB amounts of the first pixel in that order

#now i use matplotlib to see certain attributes
import matplotlib
matplotlib.use("Agg") #again this extra two lines are here to bypass the application control policy of windows
import matplotlib.pyplot as plt
plt.imshow(img)
plt.title("glass")
plt.axis("off")
plt.show()
#now using the object oriented method in matplotlib
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
print(axes.shape)
for r in range(2):
    for k in range(3):
        axes[r][k].imshow(img)
        axes[r][k].set_title(f"row {r}, col {k}")
        axes[r][k].axis("off")
plt.tight_layout()
plt.savefig("docs/something.png")#using this instead of plt.show() because windows throws an error this will open directly in vs code