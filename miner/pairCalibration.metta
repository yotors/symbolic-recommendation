;; Impression-macro CTV statistics. Each input row contains complete-population
;; counts for one impression: (total-positive total-negative applicable-positive
;; applicable-negative matched-positive matched-negative).
(= (pair-cal-add
     ($rp $rn $up $un $ip $in $wp $wn $wu $wv $wi $wj $psq $nsq $da $dp $dn)
     ($p $n $ap $an $mp $mn))
  (let* (($total (+ $p $n))
         ($a (- $ap $mp)) ($b (- $an $mn))
         ($c (- $p $ap)) ($d (- $n $an))
         ($pm (/ (+ $mp $mn) $total))
         ($nm (/ (+ $a $b) $total)))
    ((+ $rp $mp) (+ $rn $mn) (+ $up $a) (+ $un $b) (+ $ip $c) (+ $in $d)
     (+ $wp (/ $mp $total)) (+ $wn (/ $mn $total))
     (+ $wu (/ $a $total)) (+ $wv (/ $b $total))
     (+ $wi (/ $c $total)) (+ $wj (/ $d $total))
     (+ $psq (* $pm $pm)) (+ $nsq (* $nm $nm))
     (+ $da (if (> (+ $ap $an) 0) 1 0))
     (+ $dp (if (> (+ $mp $mn) 0) 1 0))
     (+ $dn (if (> (+ $a $b) 0) 1 0)))))

(= (pair-cal-count ($p $n) $target)
  (if (== $target yes) ((+ $p 1) $n) ($p (+ $n 1))))

(= (pair-cal-available $value)
  (and (!= $value "incomparable")
    (and (!= $value "unknown")
      (and (!= $value "left_known") (!= $value "right_known")))))

(= (pair-cal-all-available $values)
  (if (== $values ()) True
    (and (pair-cal-available (car-atom $values))
         (pair-cal-all-available (cdr-atom $values)))))

(= (pair-cal-result $rows $k)
  (let* (($n (size-atom $rows))
         (($rp $rn $up $un $ip $in $wp $wn $wu $wv $wi $wj $psq $nsq $da $dp $dn)
          (foldl-atom $rows (0 0 0 0 0 0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0 0 0)
            $acc $row (pair-cal-add $acc $row)))
         ($obs (+ (+ (+ (+ (+ $rp $rn) $up) $un) $ip) $in))
         ($pm (+ $wp $wn)) ($nm (+ $wu $wv)) ($am (+ $pm $nm))
         ($base (/ (+ (+ $wp $wu) $wi) $n))
         ($abase (if (> $am 0) (/ (+ $wp $wu) $am) $base))
         ($pe (if (> $psq 0) (/ (* $pm $pm) $psq) 0.0))
         ($ne (if (> $nsq 0) (/ (* $nm $nm) $nsq) 0.0)))
    (PairCal
      (Raw $rp $rn $up $un $ip $in)
      (Weighted $wp $wn $wu $wv $wi $wj)
      (Meta $n $obs $da $dp $dn)
      (Derived $base $abase
        (if (> $pm 0) (/ $wp $pm) $abase)
        (if (> $pe 0) (/ $pe (+ $pe $k)) 0.0) $pe
        (if (> $nm 0) (/ $wu $nm) $abase)
        (if (> $ne 0) (/ $ne (+ $ne $k)) 0.0) $ne
        (/ $am $n) (/ $pm $n) (if (> $am 0) (/ $pm $am) 0.0)))))
