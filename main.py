# @Time   : 2022/2/13
# @Author : Hui Yu
# @Email  : ishyu@outlook.com

import os
import torch
import argparse
import numpy as np
import json
import time

from models import FMLPRecModel
from trainers import FMLPRecTrainer
from utils import EarlyStopping, check_path, set_seed, get_local_time, get_seq_dic, get_dataloder, get_rating_matrix

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/", type=str)
    parser.add_argument("--output_dir", default="output/", type=str)
    parser.add_argument("--data_name", default="Beauty", type=str)
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--load_model", default=None, type=str)
    parser.add_argument("--result_file", help="Write precise metrics and epoch timing as JSON")
    parser.add_argument("--validation_only", action="store_true", help="Tune without evaluating the test set")

    # model args
    parser.add_argument("--model_name", default="FMLPRec", type=str)
    parser.add_argument("--hidden_size", default=64, type=int, help="hidden size of model")
    parser.add_argument("--num_hidden_layers", default=2, type=int, help="number of filter-enhanced blocks")
    parser.add_argument("--num_attention_heads", default=2, type=int)
    parser.add_argument("--hidden_act", default="gelu", type=str) # gelu relu
    parser.add_argument("--attention_probs_dropout_prob", default=0.5, type=float)
    parser.add_argument("--hidden_dropout_prob", default=0.5, type=float)
    parser.add_argument("--initializer_range", default=0.02, type=float)
    parser.add_argument("--max_seq_length", default=50, type=int)
    parser.add_argument("--no_filters", action="store_true", help="if no filters, filter layers transform to self-attention")

    # train args
    parser.add_argument("--lr", default=0.001, type=float, help="learning rate of adam")
    parser.add_argument("--batch_size", default=256, type=int, help="number of batch_size")
    parser.add_argument("--epochs", default=200, type=int, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", default=1, type=int, help="per epoch print res")
    parser.add_argument("--full_sort", action="store_true")
    parser.add_argument("--patience", default=10, type=int, help="how long to wait after last time validation loss improved")

    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--weight_decay", default=0.0, type=float, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", default=0.9, type=float, help="adam first beta value")
    parser.add_argument("--adam_beta2", default=0.999, type=float, help="adam second beta value")
    parser.add_argument("--gpu_id", default="0", type=str, help="gpu_id")
    parser.add_argument("--variance", default=5, type=float)

    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("epochs and patience must be positive")
    if args.do_eval and args.load_model is None:
        parser.error("--do_eval requires --load_model")
    if args.validation_only and args.do_eval:
        parser.error("--validation_only cannot be used with --do_eval")

    set_seed(args.seed)
    check_path(args.output_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda

    seq_dic, max_item = get_seq_dic(args)

    args.item_size = max_item + 1

    # save model args
    cur_time = get_local_time()
    if args.no_filters:
        args.model_name = "SASRec"
    args_str = f'{args.model_name}-{args.data_name}-{cur_time}'
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    print(str(args))
    with open(args.log_file, 'a') as f:
        f.write(str(args) + '\n')

    # save model
    args.checkpoint_path = os.path.join(args.output_dir, args_str + '.pt')

    train_dataloader, eval_dataloader, test_dataloader = get_dataloder(args,seq_dic)

    model = FMLPRecModel(args=args)
    trainer = FMLPRecTrainer(model, train_dataloader, eval_dataloader,
                              test_dataloader, args)

    if args.full_sort:
        args.valid_rating_matrix, args.test_rating_matrix = get_rating_matrix(args.data_name, seq_dic, max_item)

    epoch_times = []
    best_epoch = None
    best_validation = None
    test_metrics = None
    if args.do_eval:
        if args.load_model is None:
            print(f"No model input!")
            exit(0)
        else:
            args.checkpoint_path = os.path.join(args.output_dir, args.load_model + '.pt')
            trainer.load(args.checkpoint_path)
            print(f"Load model from {args.checkpoint_path} for test!")
            scores, result_info = trainer.test(0, full_sort=args.full_sort)
            test_metrics = trainer.last_metrics.copy()

    else:
        early_stopping = EarlyStopping(args.checkpoint_path, patience=args.patience, verbose=True)
        for epoch in range(args.epochs):
            if args.cuda_condition:
                torch.cuda.synchronize()
            start = time.perf_counter()
            trainer.train(epoch)
            if args.cuda_condition:
                torch.cuda.synchronize()
            epoch_times.append(time.perf_counter() - start)
            scores, _ = trainer.valid(epoch, full_sort=args.full_sort)
            # evaluate on MRR
            if best_validation is None or trainer.last_metrics['MRR'] > best_validation['MRR']:
                best_validation = trainer.last_metrics.copy()
                best_epoch = epoch
            early_stopping(np.array(scores[-1:]), trainer.model)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        print("---------------Best validation checkpoint---------------")
        # load the best model
        trainer.model.load_state_dict(torch.load(args.checkpoint_path, map_location=trainer.device))
        if args.validation_only:
            result_info = str(best_validation)
        else:
            scores, result_info = trainer.test(0, full_sort=args.full_sort)
            test_metrics = trainer.last_metrics.copy()

    if args.result_file:
        result = {
            'protocol': 'full_sort' if args.full_sort else 'sampled99',
            'validation': best_validation, 'test': test_metrics,
            'best_epoch': best_epoch, 'epochs_trained': len(epoch_times),
            'epoch_time': float(np.mean(epoch_times)) if epoch_times else None,
            'epoch_times': epoch_times, 'checkpoint': os.path.abspath(args.checkpoint_path),
            'seed': args.seed, 'device': str(trainer.device), 'torch_version': torch.__version__,
            'device_name': torch.cuda.get_device_name(0) if args.cuda_condition else 'CPU',
            'dataset': args.data_name, 'model': args.model_name,
            'config': {name: getattr(args, name) for name in
                       ('hidden_size', 'num_hidden_layers', 'max_seq_length', 'lr',
                        'batch_size', 'epochs', 'patience')},
        }
        result_dir = os.path.dirname(os.path.abspath(args.result_file))
        os.makedirs(result_dir, exist_ok=True)
        with open(args.result_file + '.tmp', 'w') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        os.replace(args.result_file + '.tmp', args.result_file)

    print(args_str)
    print(result_info)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')

if __name__ == '__main__':
    main()
