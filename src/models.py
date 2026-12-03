import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50

class Conv(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True),
                                nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True))
    def forward(self,x): return self.net(x)

class Gate(nn.Module):
    def __init__(self,g,x,i):
        super().__init__()
        self.g=nn.Sequential(nn.Conv2d(g,i,1),nn.BatchNorm2d(i))
        self.x=nn.Sequential(nn.Conv2d(x,i,1),nn.BatchNorm2d(i))
        self.psi=nn.Sequential(nn.Conv2d(i,1,1),nn.BatchNorm2d(1),nn.Sigmoid())
    def forward(self,g,x):
        import torch
        return x*self.psi(nn.functional.relu(self.g(g)+self.x(x)))

class UNet(nn.Module):
    def __init__(self,attention=False):
        super().__init__(); c=[32,64,128,256,512]; self.att=attention; self.pool=nn.MaxPool2d(2)
        self.e1=Conv(3,c[0]); self.e2=Conv(c[0],c[1]); self.e3=Conv(c[1],c[2]); self.e4=Conv(c[2],c[3]); self.mid=Conv(c[3],c[4])
        self.u4=nn.ConvTranspose2d(c[4],c[3],2,2); self.u3=nn.ConvTranspose2d(c[3],c[2],2,2)
        self.u2=nn.ConvTranspose2d(c[2],c[1],2,2); self.u1=nn.ConvTranspose2d(c[1],c[0],2,2)
        self.g4=Gate(c[3],c[3],c[3]//2); self.g3=Gate(c[2],c[2],c[2]//2)
        self.g2=Gate(c[1],c[1],c[1]//2); self.g1=Gate(c[0],c[0],c[0]//2)
        self.d4=Conv(c[3]*2,c[3]); self.d3=Conv(c[2]*2,c[2]); self.d2=Conv(c[1]*2,c[1]); self.d1=Conv(c[0]*2,c[0])
        self.out=nn.Conv2d(c[0],1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); d=self.e4(self.pool(c)); z=self.mid(self.pool(d))
        q=self.u4(z); s=self.g4(q,d) if self.att else d; q=self.d4(__import__("torch").cat([q,s],1))
        q2=self.u3(q); s=self.g3(q2,c) if self.att else c; q2=self.d3(__import__("torch").cat([q2,s],1))
        q3=self.u2(q2); s=self.g2(q3,b) if self.att else b; q3=self.d2(__import__("torch").cat([q3,s],1))
        q4=self.u1(q3); s=self.g1(q4,a) if self.att else a; q4=self.d1(__import__("torch").cat([q4,s],1))
        return self.out(q4)


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch=256):
        super().__init__()
        branches = [
            nn.Sequential(nn.Conv2d(in_ch,out_ch,1,bias=False),nn.BatchNorm2d(out_ch),nn.ReLU(True)),
        ]
        for dilation in (6,12,18):
            branches.append(nn.Sequential(
                nn.Conv2d(in_ch,out_ch,3,padding=dilation,dilation=dilation,bias=False),
                nn.BatchNorm2d(out_ch),nn.ReLU(True)))
        self.branches=nn.ModuleList(branches)
        self.pool=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(in_ch,out_ch,1,bias=False),
                                nn.ReLU(True))
        self.project=nn.Sequential(nn.Conv2d(out_ch*5,out_ch,1,bias=False),
                                   nn.BatchNorm2d(out_ch),nn.ReLU(True),nn.Dropout(.5))
    def forward(self,x):
        import torch
        import torch.nn.functional as F
        pooled=self.pool(x)
        pooled=F.interpolate(pooled,size=x.shape[-2:],mode="bilinear",align_corners=False)
        return self.project(torch.cat([*(b(x) for b in self.branches),pooled],dim=1))

class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ with a ResNet-50 encoder, ASPP and low-level feature decoder."""
    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        weights=ResNet50_Weights.DEFAULT if pretrained else None
        enc=resnet50(weights=weights)
        self.stem=nn.Sequential(enc.conv1,enc.bn1,enc.relu,enc.maxpool)
        self.layer1=enc.layer1
        self.layer2=enc.layer2
        self.layer3=enc.layer3
        self.layer4=enc.layer4
        self.aspp=ASPP(2048,256)
        self.low=nn.Sequential(nn.Conv2d(256,48,1,bias=False),nn.BatchNorm2d(48),nn.ReLU(True))
        self.decoder=nn.Sequential(
            nn.Conv2d(304,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU(True),
            nn.Conv2d(256,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU(True),
            nn.Dropout(.1),nn.Conv2d(256,1,1))
    def forward(self,x):
        import torch
        import torch.nn.functional as F
        input_size=x.shape[-2:]
        x=self.stem(x)
        low=self.layer1(x)
        x=self.layer2(low); x=self.layer3(x); x=self.layer4(x)
        high=self.aspp(x)
        high=F.interpolate(high,size=low.shape[-2:],mode="bilinear",align_corners=False)
        out=self.decoder(torch.cat([high,self.low(low)],dim=1))
        return F.interpolate(out,size=input_size,mode="bilinear",align_corners=False)

def build_model(name):
    if name=="UNet": return UNet(False)
    if name=="AttentionUNet": return UNet(True)
    if name=="DeepLabV3Plus": return DeepLabV3Plus()
    raise ValueError(name)
