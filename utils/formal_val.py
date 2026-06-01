import os
import shutil


def format_tiny_imagenet_val(data_root='data'):
    """
    Tiny-ImageNet 验证集标准化工具
    作用：读取 val_annotations.txt，将原本全挤在 images/ 下的图片，
         按类别移动到各自的子文件夹中，以完美适配 PyTorch 的 ImageFolder。
    """
    val_dir = os.path.join(data_root, 'tiny-imagenet-200', 'val')
    val_annotations_file = os.path.join(val_dir, 'val_annotations.txt')

    # 1. 检查是否需要格式化
    if not os.path.exists(val_annotations_file):
        print("✅ 验证集已经格式化过，或未找到 annotation 文件，无需执行操作。")
        return

    print(">>> 正在格式化 Tiny-ImageNet 验证集... <<<")

    # 2. 读取标签对照表
    with open(val_annotations_file, 'r') as f:
        val_labels = f.readlines()

    # 3. 极速重组文件结构
    for line in val_labels:
        parts = line.strip().split('\t')
        img_name, class_id = parts[0], parts[1]

        # 创建类别专属文件夹
        class_dir = os.path.join(val_dir, class_id)
        os.makedirs(class_dir, exist_ok=True)

        # 执行物理移动 (比 Copy 快很多)
        img_path = os.path.join(val_dir, 'images', img_name)
        if os.path.exists(img_path):
            shutil.move(img_path, os.path.join(class_dir, img_name))

    # 4. 清理残留的空文件夹和文本文件
    if os.path.exists(os.path.join(val_dir, 'images')):
        try:
            os.rmdir(os.path.join(val_dir, 'images'))
        except OSError:
            pass  # 如果不为空则忽略

    # 格式化完成后，删除 txt 文件防止重复执行报错
    os.remove(val_annotations_file)
    print("🎉 Tiny-ImageNet 验证集格式化彻底完成！现在可以直接使用 ImageFolder 加载了。")


if __name__ == '__main__':
    # 默认假设您的数据存放在项目根目录的 data/ 下
    format_tiny_imagenet_val(data_root='./data')