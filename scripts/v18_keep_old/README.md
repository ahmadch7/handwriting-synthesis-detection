# The bench of task 54: how a next version keeps V9's old lessons

Rule: `docs/v18_keep_old_plan.md`. Result: `reports/V18_CLOUD_Keep_Old_Lessons.txt`. Open pages only, no page of this project.

    export KEEP_OLD=/a/folder/outside/the/repository          # about 10 GB
    mkdir -p $KEEP_OLD/csafe $KEEP_OLD/run/data && python fetch.py      (from the top folder)      475 CSAFE scans
    for f in $KEEP_OLD/csafe/*.png; do mkdir -p $KEEP_OLD/run/data/csafe; ln -s $f $KEEP_OLD/run/data/csafe/$(basename $f .png)_s01_pLND_r01.png; done
    git clone --depth 1 https://github.com/HTR-United/cremma-wikipedia $KEEP_OLD/cremma/repo
    fonts: `npm pack @fontsource/NAME`, unpacked to $KEEP_OLD/fonts/NAME/package (81 names: fonts.txt)
    python data.py csafe; python data.py cremma; (in $KEEP_OLD) python pack.py
    python train.py oldreader 0 96000 4; python judge.py v9 oldreader_0
    ./arms.sh 64000 base_1 more_1 ... short_3      four runs at a time, about 12 minutes each
    python table.py 1 2 3; python extra.py 1 2 3
