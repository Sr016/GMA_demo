# 示例图像目录

请将测试图像放在此目录下。

## 图像要求

- 格式：JPG/PNG
- 尺寸：任意（会自动resize到224×224）
- 内容：ImageNet类别（建议使用常见物体）

## 获取样例图像

### 方法1：从ImageNet验证集提取
```bash
# 下载ImageNet验证集前1000张图片
wget https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar
tar -xvf ILSVRC2012_img_val.tar -d samples/
```

### 方法2：使用自己的图片
直接复制到 `samples/` 目录即可。

### 方法3：网络下载
```bash
# 示例：下载一张猫的图片
cd samples
curl -O https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/640px-Cat_November_2010-1a.jpg
```

## 推荐测试图像

建议选择分类清晰的图像，例如：
- 猫、狗、鸟、汽车、飞机等常见物体
- 避免抽象艺术或难以分类的图像
