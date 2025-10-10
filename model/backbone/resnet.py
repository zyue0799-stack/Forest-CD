import torch
import torch.nn as nn


__all__ = ['ResNet', 'resnet50', 'resnet101']


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4 #一个常数，用于定义输出通道的扩展比例

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        #inplanes：输入通道数。 planes：中间层的通道数  downsample：一个函数或层，用于在输入和输出大小不匹配时调整维度。
        #groups：分组卷积的组数。默认为 1（标准卷积） base_width：中间通道宽度的缩放因子。
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups

        self.conv1 = conv1x1(inplanes, width) #一个 1x1 卷积，用于减少通道数。
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)#一个 3x3 卷积，用于提取特征
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)#一个 1x1 卷积，用于将中间层通道数扩展为
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample#如果输入和输出的大小或通道数不一致，会使用这个层来调整输入
        self.stride = stride

    def forward(self, x):
        identity = x #始输入数据保存在变量 identity 中，用于稍后与主路径的输出相加

        out = self.conv1(x)#1x1 卷积（减少通道数），归一化和激活。
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)#3x3 卷积（特征提取），归一化和激活。
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)#1x1 卷积（扩展通道数），归一化。
        out = self.bn3(out)

        if self.downsample is not None:#如果 downsample 不为 None，则对 identity 进行变换以匹配主路径的输出大小。
            identity = self.downsample(x)#将主路径的输出与 identity 相加。

        out += identity
        out = self.relu(out)#相加的结果通过 ReLU 激活函数，输出最终结果

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, zero_init_residual=False, groups=1,
                 width_per_group=64, replace_stride_with_dilation=None, norm_layer=None):
        #block= Bottleneck   layers=[3, 4, 6, 3]  zero_init_residual 是否对残差块的最后归一化层进行零初始化
        #replace_stride_with_dilation：用于控制特定层是否用膨胀卷积替代步幅。
        super(ResNet, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 128 #self.inplanes：控制输入通道数，初始化为 128。
        self.dilation = 1 #self.dilation：膨胀率，默认值为 1。
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Sequential( #输入图像通过连续的三层卷积实现初始特征提取，输出通道数为 128。
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            norm_layer(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            norm_layer(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        #layer1 到 layer4 分别对应 ResNet 的四个阶段，通过 _make_layer 方法生成。
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        #初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #卷积层使用 Kaiming 初始化。
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1) #归一化层权重初始化为 1，偏置为 0。
                nn.init.constant_(m.bias, 0)
        #如果启用 zero_init_residual，对 Bottleneck 的最后归一化层进行零初始化。
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        # block=Bottleneck  planes= 每个残差块中输出的基础通道数。 blocks=该阶段包含的残差块数量 dilate=是否使用膨胀卷积
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:#如果需要膨胀卷积，将当前膨胀率乘以步幅 stride。
            self.dilation *= stride
            stride = 1

        if stride != 1 or self.inplanes != planes * block.expansion:
            #如果 stride != 1 或 输入通道数与输出通道数不同，需要调整输入以匹配输出
            downsample = nn.Sequential(#定义下采样层（downsample）：
                conv1x1(self.inplanes, planes * block.expansion, stride),#使用 1x1 卷积调整通道数和步幅。
                norm_layer(planes * block.expansion),#归一化处理匹配通道数
            )

        layers = list()#创建残差块列表：
        #第一个残差块
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion#更新通道数
        # 第2-最后一个残差块  这些模块不需要下采样，通道数保持一致。
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)#将所有残差块组合成 nn.Sequential，返回一个完整的阶段。

    def base_forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        return c1, c2, c3, c4


def _resnet(arch, block, layers, pretrained, **kwargs):
    model = ResNet(block, layers, **kwargs)
    if pretrained:
        pretrained_path = "pretrained/%s.pth" % arch
        state_dict = torch.load(pretrained_path)
        model.load_state_dict(state_dict, strict=False)
    return model


def resnet50(pretrained=False, **kwargs):
    return _resnet('resnet50', Bottleneck, [3, 4, 6, 3], pretrained, **kwargs)


def resnet101(pretrained=False, **kwargs):
    return _resnet('resnet101', Bottleneck, [3, 4, 23, 3], pretrained, **kwargs)
