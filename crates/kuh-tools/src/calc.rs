//! Tiny safe arithmetic evaluator (+ - * / ^ % parentheses, unary minus).

pub fn eval(expr: &str) -> Result<f64, String> {
    let tokens = tokenize(expr)?;
    let mut p = Parser { tokens, pos: 0 };
    let v = p.expr()?;
    if p.pos != p.tokens.len() {
        return Err("unexpected trailing input".into());
    }
    if !v.is_finite() {
        return Err("result is not finite".into());
    }
    Ok(v)
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Op(char),
    LParen,
    RParen,
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let start = i;
            let mut seen_dot = false;
            while i < chars.len() && (chars[i].is_ascii_digit() || (chars[i] == '.' && !seen_dot)) {
                if chars[i] == '.' {
                    seen_dot = true;
                }
                i += 1;
            }
            let num: String = chars[start..i].iter().collect();
            out.push(Tok::Num(num.parse::<f64>().map_err(|_| format!("bad number: {num}"))?));
        } else if "+-*/^%".contains(c) {
            out.push(Tok::Op(c));
            i += 1;
        } else if c == '(' || c == '[' {
            out.push(Tok::LParen);
            i += 1;
        } else if c == ')' || c == ']' {
            out.push(Tok::RParen);
            i += 1;
        } else if c == '×' {
            out.push(Tok::Op('*'));
            i += 1;
        } else if c == '÷' {
            out.push(Tok::Op('/'));
            i += 1;
        } else {
            return Err(format!("unexpected character: {c}"));
        }
    }
    Ok(out)
}

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }
    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        while let Some(Tok::Op(c)) = self.peek().cloned() {
            if c == '+' || c == '-' {
                self.pos += 1;
                let r = self.term()?;
                v = if c == '+' { v + r } else { v - r };
            } else {
                break;
            }
        }
        Ok(v)
    }
    fn term(&mut self) -> Result<f64, String> {
        let mut v = self.power()?;
        while let Some(Tok::Op(c)) = self.peek().cloned() {
            if c == '*' || c == '/' || c == '%' {
                self.pos += 1;
                let r = self.power()?;
                if (c == '/' || c == '%') && r == 0.0 {
                    return Err("division by zero".into());
                }
                v = match c {
                    '*' => v * r,
                    '/' => v / r,
                    _ => v % r,
                };
            } else {
                break;
            }
        }
        Ok(v)
    }
    fn power(&mut self) -> Result<f64, String> {
        let base = self.unary()?;
        if let Some(Tok::Op('^')) = self.peek().cloned() {
            self.pos += 1;
            let exp = self.power()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }
    fn unary(&mut self) -> Result<f64, String> {
        if let Some(Tok::Op(c)) = self.peek().cloned() {
            if c == '-' {
                self.pos += 1;
                return Ok(-self.unary()?);
            }
            if c == '+' {
                self.pos += 1;
                return self.unary();
            }
        }
        self.atom()
    }
    fn atom(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.expr()?;
                match self.peek() {
                    Some(Tok::RParen) => {
                        self.pos += 1;
                        Ok(v)
                    }
                    _ => Err("missing closing parenthesis".into()),
                }
            }
            _ => Err("expected a number".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic() {
        assert_eq!(eval("2 + 3 * 4").unwrap(), 14.0);
        assert_eq!(eval("(2 + 3) * 4").unwrap(), 20.0);
        assert_eq!(eval("2 ^ 10").unwrap(), 1024.0);
        assert_eq!(eval("-5 + 10 / 2").unwrap(), 0.0);
        assert!(eval("1 / 0").is_err());
        assert!(eval("2 + ").is_err());
    }
}
