"""Minimal, documented patches for the official DGCNN PyTorch code
(github.com/WangYueFt/dgcnn @ f765b469, folder pytorch/) to run on Google Colab.

None of the patches changes the model, loss, optimizer, schedule, data or augmentation.
Each one asserts that its exact target text exists, so a mismatch never passes silently,
and each is idempotent.

| Patch       | Why                                                                         |
|-------------|-----------------------------------------------------------------------------|
| resume      | Colab sessions disconnect; the original cannot resume a 250-epoch run.       |
|             | Saves checkpoint_last.t7 (model, optimizer, scheduler, epoch, best acc, RNG) |
|             | and model_last.t7 (final-epoch weights) after every epoch; resumes from it.  |
|             | The original model.t7 (= best test epoch) is kept unchanged.                |
| log_extras  | Appends lr, epoch time and peak GPU memory to each 'Test %d' log line.       |

Not patched: seeding. The original seeds torch only (seed 1). With current PyTorch, each
DataLoader worker's numpy RNG is derived from the torch seed, so the numpy augmentation is
repeatable without changes (check with diag_numpy_workers.py). 2018-era PyTorch versions gave
every worker the same numpy state instead.

Usage:
    python dgcnn_patches.py --repo /content/dgcnn --patches resume log_extras
"""
import argparse
import os


def replace(path, old, new, count=1):
    s = open(path).read()
    if new in s:
        print(f"  {os.path.basename(path)}: already patched")
        return
    n = s.count(old)
    assert n == count, f"{path}: expected {count} match(es) of target text, found {n}:\n{old}"
    open(path, "w").write(s.replace(old, new))
    print(f"  {os.path.basename(path)}: patched")


def patch_resume(main):
    replace(main,
            "    best_test_acc = 0\n    for epoch in range(args.epochs):\n",
            "    best_test_acc = 0\n"
            "    # [patch resume] continue an interrupted run (Colab disconnects)\n"
            "    start_epoch = 0\n"
            "    ckpt_last = 'checkpoints/%s/models/checkpoint_last.t7' % args.exp_name\n"
            "    if os.path.exists(ckpt_last):\n"
            "        ck = torch.load(ckpt_last, map_location=device, weights_only=False)\n"
            "        model.load_state_dict(ck['model'])\n"
            "        opt.load_state_dict(ck['opt'])\n"
            "        scheduler.load_state_dict(ck['scheduler'])\n"
            "        best_test_acc = ck['best_test_acc']\n"
            "        start_epoch = ck['epoch'] + 1\n"
            "        torch.set_rng_state(ck['torch_rng'].cpu())\n"
            "        if ck.get('cuda_rng') is not None and torch.cuda.is_available():\n"
            "            torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])\n"
            "        np.random.set_state(ck['np_rng'])\n"
            "        io.cprint('RESUMED from %s at epoch %d (best test acc so far %.6f)' % (ckpt_last, start_epoch, best_test_acc))\n"
            "    for epoch in range(start_epoch, args.epochs):\n")
    replace(main,
            "            torch.save(model.state_dict(), 'checkpoints/%s/models/model.t7' % args.exp_name)\n",
            "            torch.save(model.state_dict(), 'checkpoints/%s/models/model.t7' % args.exp_name)\n"
            "        # [patch resume] final-epoch weights + full training state, written atomically\n"
            "        torch.save(model.state_dict(), 'checkpoints/%s/models/model_last.t7' % args.exp_name)\n"
            "        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),\n"
            "                    'scheduler': scheduler.state_dict(), 'epoch': epoch,\n"
            "                    'best_test_acc': best_test_acc, 'torch_rng': torch.get_rng_state(),\n"
            "                    'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,\n"
            "                    'np_rng': np.random.get_state()}, ckpt_last + '.tmp')\n"
            "        os.replace(ckpt_last + '.tmp', ckpt_last)\n")


def patch_log_extras(main):
    replace(main, "import argparse\n", "import argparse\nimport time  # [patch log_extras]\n")
    replace(main,
            "    for epoch in range(start_epoch, args.epochs):\n        scheduler.step()\n"
            if "start_epoch" in open(main).read() else
            "    for epoch in range(args.epochs):\n        scheduler.step()\n",
            ("    for epoch in range(start_epoch, args.epochs):\n" if "start_epoch" in open(main).read()
             else "    for epoch in range(args.epochs):\n") +
            "        scheduler.step()\n"
            "        _t0 = time.time()  # [patch log_extras]\n"
            "        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()\n")
    replace(main,
            "avg_per_class_acc)\n        io.cprint(outstr)\n",
            "avg_per_class_acc)\n"
            "        outstr += ', lr: %.6f, epoch time: %.1fs, peak mem: %.0f MB' % (  # [patch log_extras]\n"
            "            opt.param_groups[0]['lr'], time.time() - _t0,\n"
            "            torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0)\n"
            "        io.cprint(outstr)\n")


PATCHES = {"resume": patch_resume, "log_extras": patch_log_extras}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--patches", nargs="+", required=True, choices=list(PATCHES))
    a = p.parse_args()
    main_py = os.path.join(a.repo, "pytorch", "main.py")
    for name in a.patches:
        print(f"[patch] {name}")
        PATCHES[name](main_py)


if __name__ == "__main__":
    main()
