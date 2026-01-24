for pred_len in 36 72 144
do
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/bytedance/ \
  --data_path rds.csv \
  --model_id rds_$seq_len_$pred_len \
  --model DeCoR \
  --data custom \
  --features M \
  --seq_len 144 \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 1113 \
  --dec_in 1113 \
  --c_out 1113 \
  --d_route 512 \
  --train_epochs 50 \
  --patience 10 \
  --des 'exp' \
  --itr 1 \

done
done