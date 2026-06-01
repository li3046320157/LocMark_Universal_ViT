import os
import shutil
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import Config

def format_cub200(root_dir):
    """
    自动解析 CUB-200，转换为标准 ImageFolder 结构 (极速移动版)
    """
    cub_dir = os.path.join(root_dir, 'CUB_200_2011')
    if not os.path.exists(cub_dir):
        raise FileNotFoundError(f"未找到 CUB_200_2011，请先解压到 {cub_dir}")

    train_dir = os.path.join(cub_dir, 'train')
    test_dir = os.path.join(cub_dir, 'test')

    if os.path.exists(train_dir) and os.path.exists(test_dir):
        return

    print(">>> 正在极速格式化 CUB-200 数据集 (按官方 train_test_split 划分)... <<<")
    images_txt = os.path.join(cub_dir, 'images.txt')
    split_txt = os.path.join(cub_dir, 'train_test_split.txt')

    images_info = {}
    with open(images_txt, 'r') as f:
        for line in f:
            img_id, img_path = line.strip().split(' ')
            images_info[img_id] = img_path

    split_info = {}
    with open(split_txt, 'r') as f:
        for line in f:
            img_id, is_train = line.strip().split(' ')
            split_info[img_id] = int(is_train)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    total_imgs = len(images_info)
    processed = 0

    for img_id, img_path in images_info.items():
        src_path = os.path.join(cub_dir, 'images', img_path)
        if not os.path.exists(src_path):
            continue

        class_name = os.path.dirname(img_path)
        file_name = os.path.basename(img_path)

        is_train_img = split_info[img_id]
        target_base = train_dir if is_train_img else test_dir
        target_class_dir = os.path.join(target_base, class_name)
        os.makedirs(target_class_dir, exist_ok=True)

        shutil.move(src_path, os.path.join(target_class_dir, file_name))

        processed += 1
        if processed % 1000 == 0:
            print(f"    已处理 {processed} / {total_imgs} 张图片...")

    print(">>> CUB-200 格式化完成！ <<<")


def get_data_loader(dataset_name, batch_size, is_train=True):
    """
    🚨 升级版 Loader：通过 is_train 参数严格区分训练集和测试集
    """
    name = dataset_name.lower()
    root = Config.DATA_DIR
    img_size = 224

    if name == 'mnist':
        norm = transforms.Normalize((0.5,), (0.5,))
        in_channels, num_classes = 1, 10
    elif name == 'cifar10':
        norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        in_channels, num_classes = 3, 10
    elif name == 'cifar100':
        norm = transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        in_channels, num_classes = 3, 100
    elif name == 'cub200':
        norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        in_channels, num_classes = 3, 200
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    # ================= 严格区分训练/测试的增强策略 =================
    if is_train:
        if name in ['cub200']:
            transform = transforms.Compose([
                transforms.RandomResizedCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(), norm
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(), norm
            ])
    else:
        # 🚨 测试集绝对不能有随机翻转和随机裁剪！
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(), norm
        ])

    # ================= 加载对应的数据集 =================
    if name == 'mnist':
        dataset = datasets.MNIST(root, train=is_train, download=True, transform=transform)
    elif name == 'cifar10':
        dataset = datasets.CIFAR10(root, train=is_train, download=True, transform=transform)
    elif name == 'cifar100':
        dataset = datasets.CIFAR100(root, train=is_train, download=True, transform=transform)
    elif name == 'cub200':
        format_cub200(root)
        phase_dir = 'train' if is_train else 'test'
        data_dir = os.path.join(root, 'CUB_200_2011', phase_dir)
        dataset = datasets.ImageFolder(data_dir, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,  # 测试集不需要 shuffle
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )

    return loader, in_channels, num_classes