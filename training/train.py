import torch
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.plugins.environments import SLURMEnvironment
import os
import warnings
import argparse
import importlib
from phase_pred_base import InSituGraphDataset

torch.multiprocessing.set_sharing_strategy('file_system')

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def worker_init_affinity(worker_id):
        os.sched_setaffinity(0, range(os.cpu_count()))

class LoadParamsFromFile(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        with values as f:
            parser.parse_args(f.read().split(), namespace)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--hparam_file", type=open, action=LoadParamsFromFile)
    
    # model name and checkpoint
    parser.add_argument("--model_name", type=str, default="GraPhAIv1")
    parser.add_argument("--restart_from", type=str)
    parser.add_argument("--weights_from", type=str)
    
    # training data
    parser.add_argument("--db_path", type=str)
    parser.add_argument("--SG", type=str, default='P-1')
    parser.add_argument("--max_index", type=int, default=20)
    parser.add_argument("--resol", type=float, nargs=2, default=[0.25, 0.5]) # sin(theta)/lambda bounds
    
    # training hyperparameters
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--wd", type=float, default=1e-6)
    parser.add_argument("--bs", type=int, default=32) # on device
    parser.add_argument("--effective_bs", type=int, default=512) # with gradient accumulation
    parser.add_argument("--N_cycles", type=int, default=1)
    
    # GCN hyperparameters
    parser.add_argument("--w_GNN", type=int, default=256)
    parser.add_argument("--N_GNN", type=int, default=9)
    
    # MLP-Mixer hyperparameters
    parser.add_argument("--N_MLP", type=int, default=8)
    parser.add_argument("--D_MLP", type=int, default=1024)
    parser.add_argument("--Dc_MLP", type=int, default=2048)
    parser.add_argument("--Dt_MLP", type=int, default=512)
    
    # training options
    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--num_devices", type=int, default=1) # GPUs per node
    parser.add_argument("--num_nodes", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--use_gpu", action='store_true') # use GPU for diff data generation
    parser.add_argument("--log_path", type=str) # path where tensorboard will write metrics and checkpoints
    parser.add_argument("--single_batch", action='store_true')
    parser.add_argument("--log_grads", action='store_true')
    parser.add_argument("--comment", type=str, default="") # for tensorboard

    args = parser.parse_args()
    
    hparams = {'batch_size': args.bs,
               'effective_bs': args.effective_bs,
               'lr': args.lr,
               'weight_decay': args.wd,
               'w_GNN': args.w_GNN,
               'N_GNN': args.N_GNN,
               'N_MLP': args.N_MLP,
               'D_MLP': args.D_MLP,
               'Dc_MLP': args.Dc_MLP,
               'Dt_MLP': args.Dt_MLP,
               'N_cycles': args.N_cycles,
               'max_index': args.max_index,
               'SG': args.SG,
               'comments': args.comment}

    if hparams['SG'] in ['P-1', 'P1']:
        hkl_shape = (2*args.max_index+1, 2*args.max_index+1, args.max_index+1)
    elif hparams['SG'] == 'P21/c':
        hkl_shape = (2*args.max_index+1, args.max_index+1, args.max_index+1)
    else:
        raise ValueError(f"check space group: {hparams['SG']}")
    
    if args.use_gpu and args.num_workers > 0:
        num_workers = 0
        print("use_gpu is set, setting num_workers = 0 to avoid CUDA initialization errors")
    else:
        num_workers = args.num_workers
    
    print(f"Training model: {args.model_name}")
    print(f"Data: {args.db_path}, {num_workers} workers, {args.num_devices} GPU(s), {args.num_nodes} node(s)")
    print(f"Model hparams: {hparams}")
    
    pl.seed_everything(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')    
    
    # prepare dataset
    dataset = InSituGraphDataset(args.db_path, SG=hparams['SG'], edge_architecture='lattice',
                                 max_index=args.max_index, resol=args.resol, use_gpu=args.use_gpu, norm=None)
    train_set, val_set = random_split(dataset, [0.999, 0.001], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_set, batch_size=hparams['batch_size'],
                              shuffle=True, generator=torch.Generator().manual_seed(42),
                              num_workers=num_workers, drop_last=True,
                              worker_init_fn=worker_init_affinity)
    val_loader = DataLoader(val_set, batch_size=hparams['batch_size'],
                              shuffle=True, generator=torch.Generator().manual_seed(42),
                              num_workers=num_workers, drop_last=True,
                              worker_init_fn=worker_init_affinity)
    
    model_class = getattr(importlib.import_module("phase_pred_models"), args.model_name)
    
    if (weight_path := args.weights_from or args.restart_from):
        model = model_class.load_from_checkpoint(weight_path)
        model.lr = hparams['lr']
        model.wd = hparams['weight_decay']
    else:
        model = model_class(hparams=hparams, log_grads=args.log_grads, log_to_file=args.log_path)
    
    if args.log_path:
        logger = pl.loggers.tensorboard.TensorBoardLogger(args.log_path, name=None)
        logger.log_hyperparams(hparams)
    else:
        logger = False
    
    # set gradient accumulation for multi-GPU and multi-node cases
    assert args.effective_bs % (args.bs * args.num_nodes * args.num_devices) == 0
    accumulate_batches = args.effective_bs // (args.bs * args.num_nodes * args.num_devices)
    assert accumulate_batches >= 1
    
    trainer = pl.Trainer(min_epochs=1, max_epochs=-1 if args.single_batch else args.num_epochs,
                          deterministic=True,
                          log_every_n_steps=64000/(args.bs*args.num_nodes*args.num_devices),
                          overfit_batches=1 if args.single_batch else 0,
                          val_check_interval=1 if args.single_batch else 640000/(args.bs*args.num_nodes*args.num_devices),
                          accumulate_grad_batches=accumulate_batches,
                          logger=logger,
                          enable_checkpointing=(args.log_path is not None),
                          num_nodes=args.num_nodes,
                          devices=args.num_devices,
                          plugins=[SLURMEnvironment(auto_requeue=False)]
                          )
    
    print(f"log_every_n_steps: {64000/(args.bs*args.num_nodes*args.num_devices)}")
    print(f"val_check_interval: {640000/(args.bs*args.num_nodes*args.num_devices)}")
    print(f"accumulate_grad_batches: {accumulate_batches}")
    
    if args.restart_from:
        trainer.fit(model, train_loader, val_loader, ckpt_path=args.restart_from)
    else:
        trainer.fit(model, train_loader, val_loader)