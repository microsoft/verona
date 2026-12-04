selection
{
  identity[T](value: T): T { value }
}

main(): none
{
  var result = 0;
  let left = array[u8]::fill(1);
  let right = array[u8]::fill(2);
  let count = if false { left.size } else { right.size };

  let filled = array[usize]::fill(1, count);
  if filled(0) != 2 { result = result + 1 }
  if selection::identity[usize](count) != 2 { result = result + 2 }

  let absent = selection::identity[usize | nomatch](if false { left.size });
  let fallback = absent else { right.size };
  if fallback != 2 { result = result + 4 }

  let present = selection::identity[usize | nomatch](if true { left.size });
  let retained = present else { right.size };
  if retained != 1 { result = result + 8 }

  ffi::exit_code(result)
}
