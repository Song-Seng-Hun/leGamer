"""Pure-Python QR encoder: byte mode, error correction level M, versions 1-6 (up to 106 bytes, enough for a LAN pairing URL).
qr_matrix(text) -> list of rows of bool (True = dark), without quiet zone; painters add a 4-module margin."""
import re

# ECC-M per version: (EC codewords per block, number of blocks, data codewords per block). All blocks are equal up to v6.
_ECC_M={1:(10,1,16),2:(16,1,28),3:(26,1,44),4:(18,2,32),5:(24,2,43),6:(16,4,27)}
_FORMAT_M=0b00   # level M in the format bits

def _gf_mul(x,y):
    z=0
    for i in range(7,-1,-1):z=(z<<1)^((z>>7)*0x11D);z^=((y>>i)&1)*x
    return z

def _rs_divisor(degree):
    result=[0]*(degree-1)+[1];root=1
    for _ in range(degree):
        for j in range(degree):
            result[j]=_gf_mul(result[j],root)
            if j+1<degree:result[j]^=result[j+1]
        root=_gf_mul(root,2)
    return result

def _rs_remainder(data,divisor):
    result=[0]*len(divisor)
    for byte in data:
        factor=byte^result.pop(0);result.append(0)
        for i,coef in enumerate(divisor):result[i]^=_gf_mul(coef,factor)
    return result

def _codewords(payload,version):
    ec_len,blocks,per_block=_ECC_M[version];capacity=blocks*per_block*8
    bits=[int(b) for b in f'0100{len(payload):08b}'+''.join(f'{byte:08b}' for byte in payload)]
    bits+=[0]*min(4,capacity-len(bits));bits+=[0]*(-len(bits)%8)
    data=[int(''.join(map(str,bits[i:i+8])),2) for i in range(0,len(bits),8)]
    data+=[(0xEC,0x11)[i%2] for i in range(capacity//8-len(data))]
    divisor=_rs_divisor(ec_len);split=[data[i*per_block:(i+1)*per_block] for i in range(blocks)]
    ecc=[_rs_remainder(block,divisor) for block in split]
    return [b[i] for i in range(per_block) for b in split]+[e[i] for i in range(ec_len) for e in ecc]

_MASKS=(lambda x,y:(x+y)%2==0,lambda x,y:y%2==0,lambda x,y:x%3==0,lambda x,y:(x+y)%3==0,
    lambda x,y:(x//3+y//2)%2==0,lambda x,y:x*y%2+x*y%3==0,lambda x,y:(x*y%2+x*y%3)%2==0,lambda x,y:((x+y)%2+x*y%3)%2==0)

class _Grid:
    def __init__(self,version):
        self.size=size=version*4+17;self.dark=[[False]*size for _ in range(size)];self.fixed=[[False]*size for _ in range(size)]
        for i in range(size):self.set(6,i,i%2==0);self.set(i,6,i%2==0)
        for x,y in ((3,3),(size-4,3),(3,size-4)):self.square(x,y,4,lambda d:d not in (2,4))
        if version>1:self.square(size-7,size-7,2,lambda d:d!=1)
        self.format_bits(0)   # reserve the format area; real bits are drawn after the mask is chosen
    def set(self,x,y,dark):self.dark[y][x]=dark;self.fixed[y][x]=True
    def square(self,cx,cy,radius,dark):
        for dy in range(-radius,radius+1):
            for dx in range(-radius,radius+1):
                if 0<=cx+dx<self.size and 0<=cy+dy<self.size:self.set(cx+dx,cy+dy,dark(max(abs(dx),abs(dy))))
    def format_bits(self,mask):
        data=_FORMAT_M<<3|mask;rem=data
        for _ in range(10):rem=(rem<<1)^((rem>>9)*0x537)
        bits=(data<<10|rem)^0x5412;bit=lambda i:(bits>>i)&1==1;n=self.size
        for i in range(6):self.set(8,i,bit(i))
        self.set(8,7,bit(6));self.set(8,8,bit(7));self.set(7,8,bit(8))
        for i in range(9,15):self.set(14-i,8,bit(i))
        for i in range(8):self.set(n-1-i,8,bit(i))
        for i in range(8,15):self.set(8,n-15+i,bit(i))
        self.set(8,n-8,True)
    def place(self,codewords):
        i=0;n=self.size;total=len(codewords)*8;right=n-1
        while right>=1:
            if right==6:right=5
            for vert in range(n):
                for x in (right,right-1):
                    y=n-1-vert if (right+1)&2==0 else vert
                    if not self.fixed[y][x] and i<total:self.dark[y][x]=(codewords[i>>3]>>(7-(i&7)))&1==1;i+=1
            right-=2
    def masked(self,mask):
        rule=_MASKS[mask];n=self.size
        return [[self.dark[y][x]^(not self.fixed[y][x] and rule(x,y)) for x in range(n)] for y in range(n)]

_FINDER_LIKE=re.compile('(?=(10111010000|00001011101))')

def _penalty(m):
    n=len(m);score=0;lines=[''.join('1' if v else '0' for v in row) for row in m]
    lines+=[''.join(lines[y][x] for y in range(n)) for x in range(n)]
    for line in lines:
        score+=sum(len(run)-2 for run in re.findall(r'0{5,}|1{5,}',line))+40*len(_FINDER_LIKE.findall('0000'+line+'0000'))   # quiet zone counts as light
    score+=3*sum(m[y][x]==m[y][x+1]==m[y+1][x]==m[y+1][x+1] for y in range(n-1) for x in range(n-1))
    total=n*n;dark=sum(map(sum,m));score+=10*((abs(dark*20-total*10)+total-1)//total-1)
    return score

def qr_matrix(text):
    """Smallest version 1-6 at level M that holds `text` (UTF-8); ValueError when it is too long."""
    payload=text.encode('utf-8')
    version=next((v for v,(_,b,d) in _ECC_M.items() if 12+8*len(payload)<=b*d*8),None)
    if version is None:raise ValueError(f'QR text too long: {len(payload)} bytes (max 106)')
    grid=_Grid(version);grid.place(_codewords(payload,version))
    best=None
    for mask in range(8):
        grid.format_bits(mask);m=grid.masked(mask);score=_penalty(m)
        if best is None or score<best[0]:best=(score,m)
    return best[1]
