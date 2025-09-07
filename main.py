import sys
import os


from trainer import Trainer
from torch.utils.tensorboard import SummaryWriter


if __name__ == '__main__':


    trainer = Trainer()


    settings = dict()


    settings['iters'] = 800000
    settings['lr'] = 2e-4
    settings['steps'] = 1000


    settings['point_path'] = os.getcwd() + '/pnt'
    settings['log_path'] = os.getcwd() + '/log'
    settings['acts_path'] = os.getcwd() + '/acts'
    os.makedirs(settings['point_path'], exist_ok=True)
    os.makedirs(settings['log_path'], exist_ok=True)
    os.makedirs(settings['acts_path'], exist_ok=True)
   
    settings['writer'] = SummaryWriter(settings['log_path'])
    settings['args'] = (3, 2)
    settings['resume'] = '-r' in sys.argv


    train = '-t' in sys.argv
    test = not train


    settings['image'] = '-s' in sys.argv


    if train:
        trainer.train(settings)
    else:
        trainer.test(settings)
