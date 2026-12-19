from learn import *
eye,head=Eye().to(dev),Head().to(dev); eye.load_state_dict(torch.load(sys.argv[1])); head.load_state_dict(torch.load(sys.argv[2])); print('from rendered pictures:',play(lambda g,x:decode(head(x)),128,30,eye=eye,bg=torch.load('bg.pt')))
